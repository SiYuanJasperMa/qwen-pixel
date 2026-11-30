"""Evaluate saved images with pinned benchmark pixel formulas; never edit images."""
from __future__ import annotations

import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

BASE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(BASE.parents[1]))
from scripts.collect_formal_progress import generation_root, MODELS


def read(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


def decode_mask(encoded, size=(512, 512)):
    import numpy as np
    values = list(map(int, encoded.split())) if isinstance(encoded, str) else encoded
    if len(values) % 2:
        raise ValueError('Incomplete official mask RLE')
    total = size[0] * size[1]
    mask = np.zeros(total, dtype=np.float32)
    for start, length in zip(values[::2], values[1::2]):
        if not 0 <= start <= total or length < 0:
            raise ValueError('Mask RLE outside image bounds')
        mask[start:start + min(length, total - start)] = 1
    mask = mask.reshape(size)
    # Preserve the boundary rule in the pinned original PIE evaluator.
    mask[0, :] = mask[-1, :] = mask[:, 0] = mask[:, -1] = 1
    return mask


def pie_pixels(source, output, encoded_mask):
    import numpy as np
    if source.size != (512, 512) or output.size != source.size:
        raise ValueError('Official PIE pixel metrics require matching 512x512 canvases')
    keep = 1 - decode_mask(encoded_mask)
    if not keep.any():
        return {'mse_unedit_part': None, 'psnr_unedit_part': None,
                'not_applicable': 'no_unedited_pixels', 'unedited_fraction': 0.0}
    a = np.asarray(source.convert('RGB')).astype(np.float32) / 255
    b = np.asarray(output.convert('RGB')).astype(np.float32) / 255
    # The official implementation zeros edited pixels and averages the entire
    # canvas, rather than dividing by only the unedited pixel count.
    a = a * keep[:, :, None]; b = b * keep[:, :, None]
    mse = float(np.mean((a - b) ** 2))
    return {'mse_unedit_part': mse,
            'psnr_unedit_part': -10 * math.log10(mse) if mse > 0 else None,
            'psnr_positive_infinity': mse == 0,
            'unedited_fraction': float(keep.mean())}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--models', nargs='+', default=MODELS)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--out', type=Path, default=BASE / 'runs/native_pixel_metrics_v1')
    p.add_argument('--once', action='store_true')
    args = p.parse_args()
    if any(model not in MODELS for model in args.models):
        p.error('Unknown model; use the fixed formal-model names')
    from PIL import Image
    directory = BASE / 'inputs/pie_bench_test'
    tasks = [json.loads(x) for x in (directory / 'tasks.jsonl').read_text().splitlines()]
    annotations = {r['case_id']: r for r in map(json.loads, (directory / 'evaluation_annotations.jsonl').read_text().splitlines())}
    if len(tasks) != 700 or {t['id'] for t in tasks} != annotations.keys():
        raise ValueError('Incomplete or mismatched PIE-Bench++ annotations')
    official = BASE / 'official_sources/pie_official_repo/evaluation'
    identity = {'protocol': 'piepp_pinned_original_pie_pixel_formulas_v1',
        'benchmark': 'PIE-Bench++', 'scheduled': len(tasks),
        'tasks_sha256': sha(directory / 'tasks.jsonl'),
        'annotations_sha256': sha(directory / 'evaluation_annotations.jsonl'),
        'official_evaluator_sha256': sha(official / 'evaluate.py'),
        'official_calculator_sha256': sha(official / 'matrics_calculator.py'),
        'official_repo_commit': '07f97f448150e2ca220bebd54c8f687c5c50c67a',
        'script_sha256': sha(Path(__file__)),
        'canvas': 'original matching 512x512 RGB; no resize, repair, or regeneration',
        'learned_metrics': 'CLIP, DINO structure distance and LPIPS remain pending',
        'comparison_scope': 'PIE-Bench++ annotations; do not compare directly with original PIE leaderboard'}
    old = read(args.out / 'identity.json')
    if old and old != identity:
        raise ValueError('Metric identity changed; preserve old namespace')
    write(args.out / 'identity.json', identity)
    print(json.dumps({'PIXEL_METRICS_READY': identity}), flush=True)

    def one(pair):
        model, task = pair
        dest = args.out / 'pie_bench' / model / (task['id'] + '.json')
        previous = read(dest)
        if previous.get('status') == 'computed':
            return
        path = generation_root(BASE, 'pie_bench', model) / task['id'] / 'result.json'
        generation = read(path)
        if not generation:
            return
        row = {'case_id': task['id'], 'model': model, 'benchmark': 'PIE-Bench++',
               'source_sha256': task['source_sha256'], 'updated': time.time()}
        output = generation.get('image') or (generation.get('execution') or {}).get('output')
        try:
            if generation.get('source_sha256') != task['source_sha256'] or generation.get('instruction') != task['instruction']:
                raise ValueError('Generation input differs from frozen task')
            if not output or not Path(output).is_file():
                row['status'] = 'output_unavailable'
            else:
                source = Path(task['image'])
                if sha(source) != task['source_sha256']:
                    raise ValueError('Source image changed')
                with Image.open(source) as a, Image.open(output) as b:
                    row.update(metrics=pie_pixels(a, b, annotations[task['id']]['mask_rle']),
                               source_size=list(a.size), output_size=list(b.size), status='computed')
                row['output_sha256'] = sha(Path(output))
        except Exception as exc:
            row.update(status='metric_pending', error_type=type(exc).__name__, error=str(exc)[:300])
        write(dest, row)

    while True:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(one, ((model, task) for model in args.models for task in tasks)))
        summary = {'updated': time.time(), **identity, 'models': {}}
        for model in args.models:
            rows = [read(f) for f in (args.out / 'pie_bench' / model).glob('*.json')]
            counts = collections.Counter(r.get('status') for r in rows)
            computed = [r for r in rows if r.get('status') == 'computed']
            valid = [r for r in computed if not r['metrics'].get('not_applicable')]
            psnr = [r['metrics']['psnr_unedit_part'] for r in valid if r['metrics']['psnr_unedit_part'] is not None]
            summary['models'][model] = {'recorded': len(rows), 'computed': len(computed),
                'scheduled': len(tasks), 'output_unavailable': counts['output_unavailable'],
                'metric_pending': counts['metric_pending'], 'generation_pending': len(tasks) - len(rows),
                'background_metric_cases': len(valid), 'background_not_applicable': len(computed) - len(valid),
                'mean_mse_unedit_part': sum(r['metrics']['mse_unedit_part'] for r in valid) / len(valid) if valid else None,
                'mean_finite_psnr_unedit_part': sum(psnr) / len(psnr) if psnr else None,
                'finite_psnr_cases': len(psnr),
                'perfect_background_cases': sum(r['metrics']['psnr_positive_infinity'] for r in valid),
                'all_outputs_computed': len(computed) == len(tasks)}
        write(args.out / 'summary.json', summary)
        print(json.dumps(summary), flush=True)
        if args.once:
            break
        time.sleep(600)


if __name__ == '__main__':
    main()
