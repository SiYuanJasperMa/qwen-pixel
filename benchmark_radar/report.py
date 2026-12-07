"""Aggregate complete, paired cells and draw a radar only from real scores."""
import argparse
import collections
import json
import math
import os
from pathlib import Path
import time

BENCHMARKS = ['MagicBrush', 'Emu Edit', 'PIE-Bench++', 'GEdit-Bench', 'ImgEdit-Bench', 'ChartSync']
MODELS = ['GPT-6.1-Sol', 'Qwen4-35B-A3B', 'Qwen-Image-2.1']


def read(path):
    return json.loads(path.read_text()) if path.is_file() else None


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def wilson(successes, count):
    if not count:
        return None
    z = 1.959963984540054
    p = successes / count
    center = (p + z * z / (2 * count)) / (1 + z * z / count)
    radius = z * math.sqrt(p * (1 - p) / count + z * z / (4 * count * count)) / (1 + z * z / count)
    return [center - radius, center + radius]


def paired(records, first, second):
    pairs = [(r[first], r[second]) for r in records if first in r and second in r]
    a = sum(x and not y for x, y in pairs)
    b = sum(y and not x for x, y in pairs)
    total = a + b
    probability = min(1.0, 2 * sum(math.comb(total, k) for k in range(min(a, b) + 1)) / 2 ** total) if total else 1.0
    return {'paired_cases': len(pairs), 'first_only_success': a, 'second_only_success': b,
            'mcnemar_exact_two_sided_p': probability,
            'difference': (sum(x for x, _ in pairs) - sum(y for _, y in pairs)) / len(pairs) if pairs else None,
            'scope': 'exploratory paired case test; source-cluster confidence intervals are a separate analysis'}


def build(plan):
    root = Path(plan['root'])
    # A plan may add fine-tuned checkpoints to the pinned comparison models.
    MODELS = list(plan.get('models', globals()['MODELS']))
    benchmarks = plan['benchmarks']
    tasks = [json.loads(line) for line in (root / 'inputs/tasks.jsonl').read_text().splitlines() if line.strip()]
    grouped = {suite: [t for t in tasks if t['benchmark'] == suite] for suite in benchmarks}
    cells, types, comparisons = {}, {}, {}
    for suite, rows in grouped.items():
        cells[suite], types[suite], per_case = {}, {}, []
        for task in rows:
            pair = {}
            for model in MODELS:
                generation = read(root / 'generation' / model / 'cases' / task['id'] / 'result.json')
                score = read(root / 'scores' / model / (task['id'] + '.json'))
                group = types[suite].setdefault(task['edit_type'], {}).setdefault(model,
                    {'scheduled': 0, 'complete': 0, 'successes': 0})
                group['scheduled'] += 1
                if score and score.get('status') in {'judged', 'method_failure'}:
                    if score['source_sha256'] != task['source_sha256'] or score['instruction'] != task['instruction']:
                        raise ValueError('Score has a different input identity')
                    group['complete'] += 1
                    group['successes'] += score.get('image_pass') is True
                    pair[model] = score.get('image_pass') is True
            per_case.append(pair)
        for model in MODELS:
            scores = [read(root / 'scores' / model / (task['id'] + '.json')) for task in rows]
            finished = [s for s in scores if s and s.get('status') in {'judged', 'method_failure'}]
            successes = sum(s.get('image_pass') is True for s in finished)
            generations = [read(root / 'generation' / model / 'cases' / task['id'] / 'result.json') for task in rows]
            complete = len(finished) == len(rows)
            cells[suite][model] = {
                'scheduled': len(rows), 'generation_records': sum(g is not None for g in generations),
                'produced_images': sum(bool(g and g.get('image')) for g in generations),
                'resolved': len(finished), 'strict_successes': successes,
                'method_failures': sum(s['status'] == 'method_failure' for s in finished),
                'score_pending': sum(bool(s and s.get('status') == 'score_pending') for s in scores),
                'strict_success_rate': successes / len(rows) if complete else None,
                'case_wilson_ci95': wilson(successes, len(rows)) if complete else None,
                'complete': complete,
                'historical_outputs_reused': sum(bool(g and g.get('cache_provenance')) for g in generations),
            }
        comparisons[suite] = {}
        if all(cells[suite][model]['complete'] for model in MODELS):
            for other in ['GPT-6.1-Sol', 'Qwen-Image-2.1']:
                comparisons[suite]['Qwen4-vs-' + other] = paired(per_case, 'Qwen4-35B-A3B', other)
    summary = {'updated': time.time(), 'name': plan['name'], 'models': MODELS,
               'benchmarks': benchmarks, 'cases': len(tasks), 'metric': 'strict edit success rate',
               'threshold': 'four grades >=4/5 and complete visible target extent',
               'sampling': '100 fixed official cases per benchmark, equal official-type coverage',
               'purpose': 'diagnostic screening; SOTA requires a full official-track comparison',
               'complete': all(cells[s][m]['complete'] for s in benchmarks for m in MODELS),
               'cells': cells, 'by_official_type': types, 'paired_comparisons': comparisons,
               'generation_protocol_id': plan['protocol_id'], 'code_commit': plan.get('code_commit')}
    write(root / 'summary.json', summary)
    site = root / 'site'
    site.mkdir(exist_ok=True)
    plot_models = [model for model in MODELS if all(cells[suite][model]['complete'] for suite in benchmarks)]
    if plot_models:
        os.environ['MPLCONFIGDIR'] = str(root / 'runtime/matplotlib')
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import numpy as np
        angles = np.linspace(0, 2 * np.pi, len(benchmarks), endpoint=False)
        angles = np.r_[angles, angles[0]]
        figure, axis = plt.subplots(figsize=(9, 8), subplot_kw={'projection': 'polar'})
        axis.set_theta_offset(np.pi / 2)
        axis.set_theta_direction(-1)
        axis.set_xticks(angles[:-1], benchmarks, fontsize=11)
        axis.set_ylim(0, 100)
        axis.set_yticks([20, 40, 60, 80, 100], ['20%', '40%', '60%', '80%', '100%'])
        colors = {'GPT-6.1-Sol': '#d67827', 'Qwen4-35B-A3B': '#2b7a78', 'Qwen-Image-2.1': '#5f50a3'}
        for model in plot_models:
            values = [100 * cells[suite][model]['strict_success_rate'] for suite in benchmarks]
            values.append(values[0])
            axis.plot(angles, values, marker='o', linewidth=2, label=model, color=colors.get(model, '#c0392b'))
            axis.fill(angles, values, alpha=.09, color=colors.get(model, '#c0392b'))
        axis.set_title('Single-call image editing: strict success\n100 fixed cases per benchmark', pad=28)
        axis.legend(loc='upper right', bbox_to_anchor=(1.30, 1.12))
        figure.tight_layout()
        for suffix in ['png', 'svg', 'pdf']:
            figure.savefig(site / ('benchmark_radar.' + suffix), dpi=220, bbox_inches='tight')
        plt.close(figure)
    rows_html = []
    for suite in benchmarks:
        values = []
        for model in MODELS:
            c = cells[suite][model]
            rate = f"{c['strict_success_rate'] * 100:.1f}%" if c['complete'] else '待完成'
            values.append(f"<td>{c['resolved']}/{c['scheduled']} · {rate}<br><small>产图 {c['produced_images']}，方法失败 {c['method_failures']}</small></td>")
        rows_html.append('<tr><th>' + suite + '</th>' + ''.join(values) + '</tr>')
    graphic = '<img src="benchmark_radar.png" style="width:min(100%,850px)">' if plot_models else '<p>雷达图等待各轴完整评分；当前真实进度如下。</p>'
    html = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Qwen Pixel · 多 benchmark 对比</title><style>body{font:16px system-ui;background:#f6f8fb;color:#15253a;max-width:1150px;margin:32px auto;padding:20px}table{border-collapse:collapse;width:100%;background:white}th,td{padding:14px;border-bottom:1px solid #dbe2eb;text-align:left}small{color:#617085}</style>
<h1>多 benchmark：程序式编辑能做什么？</h1><p>GPT-6.1-Sol、Qwen4-35B-A3B、Qwen-Image-2.1 · 每套 100 个固定官方测试样本 · 每题一次输出</p>
<p>雷达轴统一为严格编辑成功率：四维均 ≥4/5 且完整目标范围。方法失败保留在分母；服务或未完成评分保持待完成。本轮是诊断筛查。</p>'''
    html += graphic + '<table><tr><th>Benchmark</th>' + ''.join('<th>' + model + '</th>' for model in MODELS) + '</tr>' + ''.join(rows_html) + '</table>'
    html += '<p>RL 暂停；SFT 暂缓。旧 EditVal-200 与本轮官方测试筛查分别保留。</p><p>数据更新：' + time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime(summary['updated'])) + ' UTC</p></html>'
    (site / 'index.html').write_text(html)
    write(site / 'progress.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--interval', type=int, default=30)
    args = parser.parse_args()
    plan = read(args.plan)
    while True:
        summary = build(plan)
        print(json.dumps({'complete': summary['complete'], 'cells': summary['cells']}), flush=True)
        if summary['complete']:
            break
        time.sleep(args.interval)


if __name__ == '__main__':
    main()
