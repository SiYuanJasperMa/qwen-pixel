"""Score saved PIE++ outputs with the pinned original PIE learned metrics."""
import argparse
import json
import math
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True


def read(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--models', nargs='+', default=['Qwen-Image-2.1', 'GPT-6.1-Sol'])
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    base = args.project / 'benchmarks/five_suite_20261128'
    from pie_metric_runtime import configure, build, sha
    configure(base)
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    import numpy as np
    import torch
    from PIL import Image
    from scripts.collect_formal_progress import generation_root, MODELS
    from score_native_pixels import decode_mask
    if any(m not in MODELS for m in args.models):
        raise ValueError('Unknown formal model')
    verified = read(args.reference)
    if verified.get('status') != 'passed':
        raise ValueError('PIE metric references must pass before scoring')
    calculator, models = build(base, args.device)
    if models != verified['identity']:
        raise ValueError('Metric weights or library versions differ from validation')
    folder = base / 'inputs/pie_bench_test'
    tasks_file, annotations_file = folder / 'tasks.jsonl', folder / 'evaluation_annotations.jsonl'
    tasks = [json.loads(x) for x in tasks_file.read_text().splitlines()]
    annotations = {r['case_id']: r for r in (json.loads(x) for x in annotations_file.read_text().splitlines())}
    if len(tasks) != 700 or {r['id'] for r in tasks} != set(annotations):
        raise ValueError('Incomplete PIE++ official input and annotation binding')
    identity = {'protocol': 'piepp_pinned_original_pie_learned_formulas_v1', 'benchmark': 'PIE-Bench++',
                'scheduled': 700, 'tasks_sha256': sha(tasks_file), 'annotations_sha256': sha(annotations_file),
                'reference_sha256': sha(args.reference), 'models': models,
                'script_sha256': sha(Path(__file__)),
                'runtime_helper_sha256': sha(Path(__file__).with_name('pie_metric_runtime.py')),
                'mask_helper_sha256': sha(Path(__file__).with_name('score_native_pixels.py')),
                'original_repo_commit': '07f97f448150e2ca220bebd54c8f687c5c50c67a',
                'comparison_scope': 'original PIE equations under PIE-Bench++ annotations; not original PIE leaderboard',
                'canvas': 'matching native 512x512 only; no output repair or regeneration',
                'caption_policy': 'official source/target prompts with literal square brackets removed; evaluation only'}
    old = read(args.out / 'identity.json')
    if old and old != identity:
        raise ValueError('Preserve existing metric namespace on identity change')
    write(args.out / 'identity.json', identity)
    print(json.dumps({'PIE_LEARNED_MODELS_READY': identity}), flush=True)
    source_clip = {}
    keys = ['structure_distance', 'clip_source', 'clip_target', 'clip_edit', 'lpips_background', 'ssim_background']

    def summary():
        value = {'updated': time.time(), **identity, 'results': {}}
        for model in args.models:
            rows = [read(p) for p in (args.out / model).glob('*.json')]
            valid = [r for r in rows if r.get('status') == 'computed']
            result = {'scheduled': 700, 'recorded': len(rows), 'computed': len(valid),
                      'output_unavailable': sum(r.get('status') == 'output_unavailable' for r in rows),
                      'metric_pending': sum(r.get('status') == 'metric_pending' for r in rows),
                      'unrecorded': 700 - len(rows), 'background_applicable': sum(not r['background_not_applicable'] for r in valid),
                      'background_not_applicable': sum(r['background_not_applicable'] for r in valid), 'means': {},
                      'all_outputs_computed': len(valid) == 700}
            for key in keys:
                values = [r['metrics'][key] for r in valid if r['metrics'][key] is not None]
                result['means'][key] = sum(values) / len(values) if values else None
            value['results'][model] = result
        write(args.out / 'summary.json', value)
        return value

    while True:
        for model in args.models:
            for number, task in enumerate(tasks[:args.limit] if args.limit else tasks):
                dest = args.out / model / (task['id'] + '.json')
                if read(dest).get('status') == 'computed':
                    continue
                generation = read(generation_root(base, 'pie_bench', model) / task['id'] / 'result.json')
                if not generation:
                    continue
                row = {'case_id': task['id'], 'model': model, 'source_sha256': task['source_sha256'],
                       'source_group': annotations[task['id']]['original_shared_image_id'], 'updated': time.time()}
                try:
                    if generation.get('source_sha256') != task['source_sha256'] or generation.get('instruction') != task['instruction']:
                        raise ValueError('Generation differs from frozen input')
                    output = generation.get('image') or (generation.get('execution') or {}).get('output')
                    if not output or not Path(output).is_file():
                        row['status'] = 'output_unavailable'
                    else:
                        if sha(Path(task['image'])) != task['source_sha256']:
                            raise ValueError('Frozen source image changed')
                        annotation = annotations[task['id']]
                        mask = decode_mask(annotation['mask_rle'])[:, :, None].repeat(3, axis=2)
                        keep = 1 - mask
                        src_caption = annotation['source_prompt'].replace('[', '').replace(']', '')
                        tgt_caption = annotation['target_prompt'].replace('[', '').replace(']', '')
                        with Image.open(task['image']) as a, Image.open(output) as b:
                            a, b = a.convert('RGB'), b.convert('RGB')
                            if a.size != (512, 512) or b.size != a.size:
                                raise ValueError('Official PIE metrics require matching 512x512 images')
                            with torch.inference_mode():
                                if task['id'] not in source_clip:
                                    source_clip[task['id']] = calculator.calculate_clip_similarity(a, src_caption)
                                metrics = {'structure_distance': float(calculator.calculate_structure_distance(a, b)),
                                           'clip_source': source_clip[task['id']],
                                           'clip_target': calculator.calculate_clip_similarity(b, tgt_caption),
                                           'clip_edit': calculator.calculate_clip_similarity(b, tgt_caption, mask),
                                           'lpips_background': calculator.calculate_lpips(a, b, keep, keep) if keep.any() else None,
                                           'ssim_background': calculator.calculate_ssim(a, b, keep, keep) if keep.any() else None}
                        if any(v is not None and not math.isfinite(v) for v in metrics.values()):
                            raise ValueError('Nonfinite learned metric')
                        row.update(status='computed', metrics=metrics, background_not_applicable=not bool(keep.any()),
                                   output_sha256=sha(Path(output)))
                except Exception as exc:
                    row.update(status='metric_pending', error_type=type(exc).__name__, error=str(exc)[:400])
                write(dest, row)
                if number % 100 == 99:
                    summary()
            print(json.dumps(summary()), flush=True)
        if args.once:
            break
        time.sleep(600)


if __name__ == '__main__':
    main()
