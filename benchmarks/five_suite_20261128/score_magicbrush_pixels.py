"""MagicBrush official all-turn L1/L2 formulas over immutable saved outputs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import time

BASE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(BASE))
from score_native_pixels import read, write, sha
from scripts.collect_formal_progress import generation_root, MODELS


def distance(output, target):
    import numpy as np
    generated = output.convert('RGB').resize(target.size)
    a = np.asarray(generated).astype(np.float32) / 255
    b = np.asarray(target.convert('RGB')).astype(np.float32) / 255
    delta = a - b
    return {'l1': float(np.mean(np.abs(delta))), 'l2': float(np.mean(delta ** 2))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--models', nargs='+', default=MODELS)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--out', type=Path, default=BASE / 'runs/magicbrush_pixel_metrics_v1')
    p.add_argument('--once', action='store_true')
    args = p.parse_args()
    if any(model not in MODELS for model in args.models):
        p.error('Unknown formal-model name')
    from PIL import Image
    tasks_file = BASE / 'inputs/magicbrush_test/tasks.jsonl'
    tasks = [json.loads(x) for x in tasks_file.read_text().splitlines()]
    if len(tasks) != 1053 or not all(t.get('reference_image') and t.get('reference_sha256') for t in tasks):
        raise ValueError('Incomplete official all-turn targets')
    source = BASE / 'official_sources/magicbrush_official_eval'
    provenance = read(source / 'source.json')
    if sha(source / 'image_eval.py') != provenance['files']['image_eval.py']['sha256']:
        raise ValueError('Pinned official evaluator changed')
    identity = {'protocol': 'magicbrush_pinned_all_turn_l1_l2_v1', 'benchmark': 'MagicBrush',
                'setting': 'single-turn all-turn, 1053 independently provided official sources',
                'tasks_sha256': sha(tasks_file), 'scheduled': len(tasks),
                'script_sha256': sha(Path(__file__)), 'shared_helpers_sha256': sha(BASE / 'score_native_pixels.py'),
                'official_commit': provenance['commit'], 'official_evaluator_sha256': sha(source / 'image_eval.py'),
                'metric_definition': 'official RGB ToTensor [0,1], L1 mean absolute error; L2 mean squared error',
                'canvas': 'generated RGB resized with PIL default to frozen target dimensions for evaluation only',
                'learned_metrics': 'official CLIP-I, CLIP-T and DINO remain pending',
                'comparison_scope': 'frozen evaluation reference bytes; not a multi-turn/final-turn result'}
    old = read(args.out / 'identity.json')
    if old and old != identity:
        raise ValueError('Preserve old metric namespace when identity changes')
    write(args.out / 'identity.json', identity)
    print(json.dumps({'MAGICBRUSH_PIXEL_METRICS_READY': identity}), flush=True)

    def one(pair):
        model, task = pair
        dest = args.out / model / (task['id'] + '.json')
        if read(dest).get('status') == 'computed':
            return
        generated = read(generation_root(BASE, 'magicbrush', model) / task['id'] / 'result.json')
        if not generated:
            return
        row = {'case_id': task['id'], 'model': model, 'source_sha256': task['source_sha256'],
               'reference_sha256': task['reference_sha256'], 'updated': time.time()}
        output = generated.get('image') or (generated.get('execution') or {}).get('output')
        try:
            if generated.get('source_sha256') != task['source_sha256'] or generated.get('instruction') != task['instruction']:
                raise ValueError('Generated input differs from frozen case')
            if not output or not Path(output).is_file():
                row['status'] = 'output_unavailable'
            else:
                target = Path(task['reference_image'])
                if sha(target) != task['reference_sha256']:
                    raise ValueError('Frozen target changed')
                with Image.open(output) as a, Image.open(target) as b:
                    row.update(status='computed', metrics=distance(a, b),
                               output_size=list(a.size), target_size=list(b.size))
                row['output_sha256'] = sha(Path(output))
        except Exception as exc:
            row.update(status='metric_pending', error_type=type(exc).__name__, error=str(exc)[:300])
        write(dest, row)

    while True:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(one, ((m, task) for m in args.models for task in tasks)))
        summary = {'updated': time.time(), **identity, 'models': {}}
        for model in args.models:
            rows = [read(f) for f in (args.out / model).glob('*.json')]
            computed = [r for r in rows if r.get('status') == 'computed']
            summary['models'][model] = {'scheduled': len(tasks), 'recorded': len(rows), 'computed': len(computed),
                'output_unavailable': sum(r.get('status') == 'output_unavailable' for r in rows),
                'metric_pending': sum(r.get('status') == 'metric_pending' for r in rows),
                'generation_pending': len(tasks) - len(rows),
                'mean_l1': sum(r['metrics']['l1'] for r in computed) / len(computed) if computed else None,
                'mean_l2': sum(r['metrics']['l2'] for r in computed) / len(computed) if computed else None,
                'all_outputs_computed': len(computed) == len(tasks)}
        write(args.out / 'summary.json', summary)
        print(json.dumps(summary), flush=True)
        if args.once:
            break
        time.sleep(600)


if __name__ == '__main__':
    main()
