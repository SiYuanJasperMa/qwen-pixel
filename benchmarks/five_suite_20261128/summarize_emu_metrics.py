"""Reconcile saved Emu metrics and cluster-bootstrap complete models by source family."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

METRICS = ['clip_im', 'dino', 'clip_out', 'clip_dir', 'l1']
MODELS = ['Qwen-Image-2.1', 'GPT-6.1-Sol', 'GPT-6.2-Sol', 'DeepSeek-V4.1-Flash',
          'GLM-5.4', 'Qwen3.8-27B', 'Qwen3.5-9B']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cluster_interval(values, groups, replicates=2000, seed=42):
    import numpy as np
    unique = sorted(set(groups))
    by_id = {name: i for i, name in enumerate(unique)}
    sums = np.zeros((len(unique), values.shape[1]), dtype=np.float64)
    counts = np.zeros(len(unique), dtype=np.float64)
    for row, group in zip(values, groups):
        sums[by_id[group]] += row
        counts[by_id[group]] += 1
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(len(unique), np.full(len(unique), 1 / len(unique)), size=replicates)
    samples = (draws @ sums) / (draws @ counts)[:, None]
    bounds = np.quantile(samples, [.025, .975], axis=0)
    return bounds.T, len(unique)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    base = args.project / 'benchmarks/five_suite_20261128'
    root = base / 'runs/emu_paper_metrics_v1'
    identity = json.loads((root / 'identity.json').read_text())
    if identity['protocol'] != 'emu_paper_definitions_clip_b32_dino_s16_v1':
        raise ValueError('Unexpected Emu metric protocol')
    tasks_file = base / 'inputs/emu_edit_test/tasks.jsonl'
    if sha(tasks_file) != identity['tasks_sha256']:
        raise ValueError('Frozen test changed')
    tasks = [json.loads(x) for x in tasks_file.read_text().splitlines()]
    group_root = base / 'training_assets/emu_metric_text_v1'
    grouping = json.loads((group_root / 'source_groups_manifest.json').read_text())
    group_file = group_root / 'source_groups.jsonl'
    if grouping['status'] != 'passed' or sha(group_file) != grouping['source_groups_sha256']:
        raise ValueError('Source-family grouping is not verified')
    if grouping['tasks_sha256'] != identity['tasks_sha256']:
        raise ValueError('Grouping belongs to another test version')
    groups = {r['case_id']: r for r in (json.loads(x) for x in group_file.read_text().splitlines())}
    if len(tasks) != 3589 or len(groups) != 3589:
        raise ValueError('Incomplete official denominator')
    summary = {'updated': time.time(), 'protocol': identity['protocol'], 'scheduled': 3589,
               'tasks_sha256': identity['tasks_sha256'], 'identity_sha256': sha(root / 'identity.json'),
               'source_groups_sha256': sha(group_file), 'source_families': 535,
               'script_sha256': sha(Path(__file__)), 'bootstrap': {'seed': 42, 'replicates': 2000,
               'interval': 'percentile 95%; resample official image families and retain all case weights',
               'mean': 'official micro mean over cases; intervals only for complete 3589-image models'}, 'models': {}}
    import numpy as np
    for model in MODELS:
        rows = []
        unavailable = pending = 0
        for task in tasks:
            path = root / model / (task['id'] + '.json')
            if not path.is_file():
                continue
            row = json.loads(path.read_text())
            if row['case_id'] != task['id'] or row['source_sha256'] != task['source_sha256']:
                raise ValueError('Metric case/source mismatch')
            if row.get('status') == 'computed':
                if not all(math.isfinite(row['metrics'][key]) for key in METRICS):
                    raise ValueError('Nonfinite metric')
                rows.append(row)
            else:
                unavailable += row.get('status') == 'output_unavailable'
                pending += row.get('status') == 'metric_pending'
        entry = {'computed': len(rows), 'scheduled': 3589, 'output_unavailable': unavailable,
                 'metric_pending': pending, 'unrecorded': 3589 - len(rows) - unavailable - pending,
                 'means': {key: sum(r['metrics'][key] for r in rows) / len(rows) if rows else None for key in METRICS},
                 'complete_for_official_metrics': len(rows) == 3589, 'ci95': None,
                 'zero_image_delta': sum(r['zero_image_delta'] for r in rows),
                 'zero_caption_delta': sum(r['zero_caption_delta'] for r in rows)}
        if len(rows) == 3589:
            values = np.array([[r['metrics'][key] for key in METRICS] for r in rows], dtype=np.float64)
            source_groups = [groups[r['case_id']]['group'] for r in rows]
            bounds, n = cluster_interval(values, source_groups)
            if n != 535:
                raise ValueError('Complete model does not cover all original families')
            entry['ci95'] = {key: list(map(float, bounds[i])) for i, key in enumerate(METRICS)}
            entry['source_families'] = n
        summary['models'][model] = entry
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temp = args.out.with_suffix('.tmp')
    temp.write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    temp.replace(args.out)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
