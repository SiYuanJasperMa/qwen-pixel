"""Reconcile full ImgEdit denominators and source-group uncertainty offline."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np

sys.dont_write_bytecode = True
from collect_formal_progress import generation_root, verdict


def read(path):
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def status_for(task, generation, score, folder, protocol):
    if not generation:
        return 'generation_pending'
    if generation.get('source_sha256') != task['source_sha256'] or generation.get('instruction') != task['instruction']:
        raise ValueError('Editing input differs from frozen benchmark')
    output = generation.get('image') or (generation.get('execution') or {}).get('output')
    if not output:
        return verdict(task, generation, {}, folder)
    if not Path(output).is_file():
        return 'saved_output_missing'
    if score.get('status') not in ('computed', 'judge_parse_pending', 'judge_transport_pending'):
        return 'judge_pending'
    if any(score.get(k) != v for k, v in {'case_id': task['id'], 'instruction': task['instruction'],
                                         'source_sha256': task['source_sha256'], 'protocol': protocol}.items()):
        raise ValueError('Independent score input differs from frozen benchmark')
    if score['status'] == 'computed':
        if len(score['grades']) != 3 or any(not 1 <= x['score'] <= 5 for x in score['grades']):
            raise ValueError('Incomplete rubric score')
        if score['mean_score'] != round(sum(x['score'] for x in score['grades']) / 3, 2):
            raise ValueError('Independent score differs from original mean formula')
    return score['status']


def group_bootstrap(rows, n=2000, seed=20261201):
    groups = sorted({r['source_group'] for r in rows})
    sums = np.array([sum(r['mean_score'] for r in rows if r['source_group'] == g) for g in groups])
    counts = np.array([sum(r['source_group'] == g for r in rows) for g in groups])
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, len(groups), size=(n, len(groups)))
    means = sums[draw].sum(axis=1) / counts[draw].sum(axis=1)
    return {'valid_cases': len(rows), 'valid_source_groups': len(groups),
            'mean': sum(r['mean_score'] for r in rows) / len(rows),
            'ci95': np.quantile(means, [0.025, 0.975]).tolist(),
            'scope': 'conditional mean on valid outputs only; excludes missing images and grading replies'}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--project', type=Path, required=True)
    p.add_argument('--scores', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    base = args.project / 'benchmarks/five_suite_20261128'
    path = base / 'inputs/imgedit_singleturn/tasks.jsonl'
    frozen = read(path.parent / 'manifest.json')
    identity = read(args.scores / 'identity.json')
    if digest(path) != frozen['task_sha256'] or identity['tasks_sha256'] != frozen['task_sha256']:
        raise ValueError('Official benchmark identity changed')
    tasks = [json.loads(line) for line in path.read_text().splitlines()]
    groups = {t['source_group'] for t in tasks}
    if len(tasks) != 737 or len(groups) != frozen['source_groups'] or len({t['id'] for t in tasks}) != 737:
        raise ValueError('Official denominator or grouping differs')
    summary = {'status': 'passed', 'updated': time.time(), 'protocol': identity['protocol'],
               'judge_model': identity['judge_model'], 'tasks_sha256': digest(path),
               'rubric_sha256': identity['rubric_sha256'], 'benchmark': 'ImgEdit-Bench Basic',
               'scheduled': 737, 'source_groups': len(groups), 'models': {},
               'script_sha256': digest(Path(__file__)),
               'denominator_policy': 'All frozen cases; saved output awaiting grading is judge_pending, not generation_pending',
               'comparison_scope': identity['comparison_scope'], 'aggregate': identity['aggregate'],
               'bootstrap': {'replicates': 2000, 'seed': 20261201, 'unit': 'frozen source RGB group',
                             'weighting': 'case weighted within each resampled source group'},
               'editing_model_calls': 0, 'grading_model_calls': 0,
               'score_coverage_complete': False}
    import generation_protocol_failures
    summary['protocol_failure_helper_sha256'] = digest(Path(generation_protocol_failures.__file__))
    details = []
    for model in identity['models']:
        root = generation_root(base, 'imgedit', model)
        counts = Counter()
        valid = []
        for task in tasks:
            folder = root / task['id']
            generation = read(folder / 'result.json')
            score = read(args.scores / 'scores' / model / (task['id'] + '.json'))
            status = status_for(task, generation, score, folder, identity['protocol'])
            counts[status] += 1
            if status == 'computed':
                reply = args.scores / 'completed_replies' / model / (task['id'] + '.json')
                if not reply.exists() or digest(reply) != score['completed_reply_sha256']:
                    raise ValueError('Completed grading reply missing or changed')
                saved = read(reply)
                if saved.get('output_sha256') != score['output_sha256'] or not saved.get('call_metadata', {}).get('finish_reason'):
                    raise ValueError('Grading completion evidence or image binding missing')
                valid.append({**score, 'source_group': task['source_group']})
            details.append({'model': model, 'case_id': task['id'], 'source_group': task['source_group'], 'status': status})
        if sum(counts.values()) != 737:
            raise ValueError('Incomplete full denominator')
        by_type = {}
        for kind, n in frozen['types'].items():
            values = [r['mean_score'] for r in valid if r['edit_type'] == kind]
            by_type[kind] = {'scheduled': n, 'computed': len(values),
                             'mean': round(sum(values) / len(values), 2) if values else None}
        row = {'scheduled': 737, 'recorded': 737 - counts['generation_pending'],
               'computed': len(valid), 'counts': dict(counts),
               'generation_pending': counts['generation_pending'], 'by_type': by_type,
               'mean_score_on_valid_outputs': sum(r['mean_score'] for r in valid) / len(valid) if valid else None,
               'constraint_violations': sum(r['constraint_violation'] for r in valid),
               'full_image_score_coverage': len(valid) == 737, 'ranking_ready': len(valid) == 737,
               'self_judging': model == identity['judge_model']}
        if valid:
            row['conditional_uncertainty'] = group_bootstrap(valid)
        summary['models'][model] = row
    summary['score_coverage_complete'] = all(r['full_image_score_coverage'] for r in summary['models'].values())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    detail = args.out.with_suffix('.cases.jsonl')
    detail.write_text(''.join(json.dumps(r) + '\n' for r in details))
    summary['case_status_sha256'] = digest(detail)
    temp = args.out.with_suffix('.tmp')
    temp.write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    temp.replace(args.out)
    print(json.dumps({'status': 'passed', 'source_groups': len(groups), 'models': {
        m: {'computed': r['computed'], 'counts': r['counts']} for m, r in summary['models'].items()}}), flush=True)


if __name__ == '__main__':
    main()
