"""Audit saved PIE++ scores and bootstrap over actual identical RGB sources."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--models', nargs='+', default=['Qwen-Image-2.1'])
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    import numpy as np
    from PIL import Image
    base = args.project / 'benchmarks/five_suite_20261128'
    learned = base / 'runs/pie_learned_metrics_v1'
    pixels = base / 'runs/native_pixel_metrics_v1'
    tasks_path = base / 'inputs/pie_bench_test/tasks.jsonl'
    annotations_path = tasks_path.parent / 'evaluation_annotations.jsonl'
    tasks = [json.loads(x) for x in tasks_path.read_text().splitlines()]
    annotations = {r['case_id']: r for r in map(json.loads, annotations_path.read_text().splitlines())}
    identity = read(learned / 'identity.json')
    pixel_identity = read(pixels / 'identity.json')
    for item in [identity, pixel_identity]:
        if item['tasks_sha256'] != sha(tasks_path) or item['annotations_sha256'] != sha(annotations_path):
            raise ValueError('Scores are not bound to the current frozen PIE++ inputs')
    if len(tasks) != 700 or len(annotations) != 700:
        raise ValueError('Incomplete official test denominator')
    groups = {}
    for task in tasks:
        source = Path(task['image'])
        if sha(source) != task['source_sha256']:
            raise ValueError('Frozen source changed')
        with Image.open(source) as image:
            image = image.convert('RGB')
            rgb = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
        if rgb != annotations[task['id']]['source_rgb_sha256']:
            raise ValueError('Original source RGB annotation differs')
        groups[task['id']] = rgb
    group_names = sorted(set(groups.values()))
    group_index = {name: i for i, name in enumerate(group_names)}
    rng = np.random.default_rng(42)
    draws = rng.integers(0, len(group_names), size=(2000, len(group_names)))
    keys = ['structure_distance', 'clip_source', 'clip_target', 'clip_edit',
            'lpips_background', 'ssim_background', 'mse_background', 'psnr_background_finite']
    result = {'checked': time.time(), 'status': 'passed',
              'protocol': identity['protocol'], 'tasks_sha256': sha(tasks_path),
              'annotations_sha256': sha(annotations_path), 'script_sha256': sha(Path(__file__)),
              'learned_identity_sha256': sha(learned / 'identity.json'),
              'pixel_identity_sha256': sha(pixels / 'identity.json'), 'scheduled': 700,
              'source_groups': len(group_names),
              'grouping': 'SHA256(str(size)+RGB bytes), matching the frozen exporter and verified against every source; repeated RGB images stay together',
              'bootstrap': {'replicates': 2000, 'seed': 42, 'method': 'resample source groups, retain all cases and case-weighted mean; percentile 95% CI'},
              'models': {}}
    for model in args.models:
        rows = []
        for task in tasks:
            a = read(learned / model / (task['id'] + '.json'))
            b = read(pixels / 'pie_bench' / model / (task['id'] + '.json'))
            if a['status'] != 'computed' or b['status'] != 'computed':
                raise ValueError('Full-output statistics require all 700 saved outputs for ' + model)
            if a['case_id'] != task['id'] or b['case_id'] != task['id']:
                raise ValueError('Score case identity differs')
            if a['source_sha256'] != task['source_sha256'] or b['source_sha256'] != task['source_sha256']:
                raise ValueError('Score source identity differs')
            if a['output_sha256'] != b['output_sha256']:
                raise ValueError('Learned and pixel metrics scored different images')
            values = dict(a['metrics'])
            values['mse_background'] = b['metrics'].get('mse_unedit_part')
            values['psnr_background_finite'] = b['metrics'].get('psnr_unedit_part')
            if a['background_not_applicable'] != bool(b['metrics'].get('not_applicable')):
                raise ValueError('Background applicability differs')
            rows.append((task['id'], values, b['metrics']))
        entry = {'computed': 700, 'complete_for_official_metrics': True, 'means': {}, 'ci95': {},
                 'metric_cases': {}, 'bootstrap_empty_draws': {},
                 'background_applicable': sum(not r[2].get('not_applicable') for r in rows),
                 'background_not_applicable': sum(bool(r[2].get('not_applicable')) for r in rows),
                 'psnr_positive_infinity': sum(r[2].get('psnr_positive_infinity') is True for r in rows)}
        for key in keys:
            sums = np.zeros(len(group_names)); counts = np.zeros(len(group_names))
            for case_id, values, _ in rows:
                value = values[key]
                if value is None:
                    continue
                if not np.isfinite(value):
                    raise ValueError('Nonfinite saved score')
                i = group_index[groups[case_id]]
                sums[i] += value; counts[i] += 1
            entry['metric_cases'][key] = int(counts.sum())
            entry['means'][key] = float(sums.sum() / counts.sum()) if counts.sum() else None
            denominators = counts[draws].sum(axis=1)
            usable = denominators > 0
            boot = sums[draws].sum(axis=1)[usable] / denominators[usable]
            entry['bootstrap_empty_draws'][key] = int((~usable).sum())
            entry['ci95'][key] = np.quantile(boot, [.025, .975]).tolist() if len(boot) else None
        result['models'][model] = entry
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temp = args.out.with_suffix('.tmp')
    temp.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    temp.replace(args.out)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
