"""Radar of strict edit success for the pinned models plus fine-tuned Qwen4 checkpoints."""
import argparse
import json
import os
import time
import re
from pathlib import Path

BASE_COLORS = {'GPT-6.1-Sol': '#d67827', 'Qwen4-35B-A3B': '#2b7a78', 'Qwen-Image-2.1': '#5f50a3'}
EXTRA_COLORS = ['#c0392b', '#1f6feb', '#0a7d32', '#8e44ad']


def read(path):
    return json.loads(path.read_bytes()) if path.is_file() else None


def build(plan, extras):
    root = Path(plan['root'])
    benchmarks = plan['benchmarks']
    tasks = [json.loads(line) for line in (root / 'inputs/tasks.jsonl').read_text().splitlines() if line.strip()]
    models = list(dict.fromkeys(plan['models'] + [m['name'] for m in extras]))
    grouped = {suite: [t for t in tasks if t['benchmark'] == suite] for suite in benchmarks}
    model_roots = {extra['name']: Path(extra['root']) for extra in extras if extra.get('root')}
    for extra_root in model_roots.values():
        if (extra_root / 'inputs/tasks.jsonl').read_bytes() != (root / 'inputs/tasks.jsonl').read_bytes():
            raise ValueError('Every extra model must use the identical fixed case manifest')
    cells = {}
    for suite, rows in grouped.items():
        cells[suite] = {}
        for model in models:
            model_root = model_roots.get(model, root)
            scores = [read(model_root / 'scores' / model / (task['id'] + '.json')) for task in rows]
            finished = [s for s in scores if s and s.get('status') in {'judged', 'method_failure'}]
            successes = sum(s.get('image_pass') is True for s in finished)
            generations = [read(model_root / 'generation' / model / 'cases' / task['id'] / 'result.json') for task in rows]
            if model in model_roots:
                for task, score, generation in zip(rows, scores, generations):
                    for record in (score, generation):
                        if record and (record.get('model') != model or any(record.get(k) != task[k]
                                for k in ('id', 'instruction', 'source_sha256'))):
                            raise ValueError('Extra model score or output belongs to a different case')
            complete = len(finished) == len(rows)
            cells[suite][model] = {
                'scheduled': len(rows), 'resolved': len(finished), 'strict_successes': successes,
                'produced_images': sum(bool(g and g.get('image')) for g in generations),
                'method_failures': sum(s['status'] == 'method_failure' for s in finished),
                'score_pending': sum(bool(s and s.get('status') == 'score_pending') for s in scores),
                'strict_success_rate': successes / len(rows) if complete else None, 'complete': complete}
    return {'updated_at': time.time(), 'name': plan['name'], 'models': models, 'benchmarks': benchmarks,
            'cases': len(tasks), 'metric': 'strict edit success rate',
            'threshold': 'four grades >=4/5 and complete visible target extent', 'cells': cells,
            'extra_models': extras, 'generation_protocol_id': plan['protocol_id']}


def draw(summary, plan, out):
    os.environ['MPLCONFIGDIR'] = str(Path(plan['root']) / 'runtime/matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    benchmarks = summary['benchmarks']
    plot = [m for m in summary['models'] if any(summary['cells'][s][m]['complete'] for s in benchmarks)]
    primary = [(int(match.group(1)), m) for m in plot
               if (match := re.fullmatch(r'Qwen4-LoRA-r128-step(\d+)', m))]
    if primary:
        focus = {max(primary)[1]} | {m for step, m in primary if step in {2515, 5030}}
        focus.update(extra['name'].removesuffix('-Agentic-3call') for extra in summary['extra_models']
                     if extra.get('inference_mode') == 'agentic')
        primary_names = {m for step, m in primary}
        plot = [m for m in plot if m not in primary_names or m in focus]
    if not plot:
        return []
    angles = np.linspace(0, 2 * np.pi, len(benchmarks), endpoint=False)
    angles = np.r_[angles, angles[0]]
    figure, axis = plt.subplots(figsize=(9.5, 8.5), subplot_kw={'projection': 'polar'})
    axis.set_theta_offset(np.pi / 2)
    axis.set_theta_direction(-1)
    axis.set_xticks(angles[:-1], benchmarks, fontsize=11)
    axis.set_ylim(0, 100)
    axis.set_yticks([20, 40, 60, 80, 100], ['20%', '40%', '60%', '80%', '100%'])
    colors = dict(BASE_COLORS)
    for i, extra in enumerate(summary['extra_models']):
        colors[extra['name']] = EXTRA_COLORS[i % len(EXTRA_COLORS)]
        if extra.get('inference_mode') == 'agentic':
            colors[extra['name']] = ('#d02670' if extra['name'].startswith('GPT') else
                                     '#008b8b' if 'LoRA' not in extra['name'] else '#003d1b')
        elif extra['name'].startswith('Qwen4-LoRA-r128-'):
            colors[extra['name']] = '#52a56e' if extra['name'].endswith('step2515') else '#087b36'
    labels = {m['name']: m['label'] for m in summary['extra_models']}
    for model in plot:
        complete_axes = sum(summary['cells'][suite][model]['complete'] for suite in benchmarks)
        complete = complete_axes == len(benchmarks)
        values = [100 * summary['cells'][suite][model]['strict_success_rate']
                  if summary['cells'][suite][model]['complete'] else np.nan for suite in benchmarks]
        values.append(values[0])
        style = {'linewidth': 2.6} if model in labels else {'linewidth': 1.8, 'linestyle': '--'}
        label = labels.get(model, model)
        if not complete:
            label += f' [{complete_axes}/{len(benchmarks)} benchmarks]'
        axis.plot(angles, values, marker='o', markersize=6 if model in labels else 4,
                  label=label, color=colors[model], **style)
        if complete:
            axis.fill(angles, values, alpha=.07, color=colors[model])
    has_agentic = any(extra.get('inference_mode') == 'agentic' for extra in summary['extra_models'])
    axis.set_title(('Image editing: single-call vs agentic refinement' if has_agentic else
                   'Single-call image editing: strict success') + '\n100 fixed cases per benchmark', pad=28)
    axis.legend(loc='upper right', bbox_to_anchor=(1.42, 1.14), fontsize=10)
    if any(not all(summary['cells'][s][m]['complete'] for s in benchmarks) for m in plot):
        figure.text(.5, .01, 'Open curves show completed benchmarks only; pending axes are omitted.',
                    ha='center', fontsize=10, color='#555555')
    figure.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    for suffix in ['png', 'svg']:
        figure.savefig(out / ('sft_radar.' + suffix), dpi=200, bbox_inches='tight')
    plt.close(figure)
    return plot


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--extras', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    plan = json.loads(a.plan.read_text())
    extras = json.loads(a.extras.read_text())
    summary = build(plan, extras)
    plotted = draw(summary, plan, a.output)
    summary['plotted_models'] = plotted
    summary['complete_models'] = [m for m in plotted
                                 if all(summary['cells'][s][m]['complete'] for s in summary['benchmarks'])]
    summary['plot_protocol'] = 'complete_axes_only_nan_gaps_no_partial_fill_v1'
    (a.output / 'sft_radar.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1) + '\n')
    print(json.dumps({'plotted': plotted, 'rates': {m: {s: summary['cells'][s][m]['strict_success_rate'] for s in summary['benchmarks']}
                                                     for m in plotted}}, ensure_ascii=False))


if __name__ == '__main__':
    main()
