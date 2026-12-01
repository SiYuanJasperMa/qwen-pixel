"""Freeze a model-specific eligible subset using the actual training processor."""
from __future__ import annotations

import argparse
import collections
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time

sys.dont_write_bytecode = True


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(part)
    return h.hexdigest()


def write(path, value):
    temp = path.with_suffix('.tmp')
    with temp.open('w') as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--project', type=Path, required=True)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--model-id', required=True)
    p.add_argument('--revision', required=True)
    p.add_argument('--weight-manifest', type=Path, required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    if args.workers < 1 or not args.out.resolve().is_relative_to(args.project.resolve()):
        raise ValueError('Positive worker count and project-contained output required')
    if args.out.resolve() == args.data.parent.resolve():
        raise ValueError('Frozen source data must never be overwritten')
    base_manifest = json.loads(args.data.with_name('manifest.json').read_text())
    if not (base_manifest['final_frozen'] and base_manifest['all_tests_protected']):
        raise ValueError('Complete frozen test protection is required')
    data_sha = sha(args.data)
    if data_sha != base_manifest['train_sha256']:
        raise ValueError('Frozen training source changed')
    weights = json.loads(args.weight_manifest.read_text())
    if (weights['model_id'], weights['revision']) != (args.model_id, args.revision):
        raise ValueError('Model identity differs from cached native baseline')
    for item in weights['files']:
        if Path(item['path']).stat().st_size != item['bytes']:
            raise ValueError('Cached model weight size differs')
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / 'manifest.json').exists():
        raise ValueError('Completed budget freeze already exists')
    if (args.out / 'audit.jsonl').exists() and not args.resume:
        raise ValueError('Previous audit exists; inspect before explicit resume')
    processor_files = {f.name: sha(f) for f in args.model.iterdir()
                       if f.is_file() and f.suffix in ('.json', '.jinja')}
    identity = {'model_id': args.model_id, 'revision': args.revision,
                'source_train_sha256': data_sha, 'processor_files': processor_files,
                'weight_manifest_sha256': sha(args.weight_manifest),
                'code_sha256': sha(Path(__file__)), 'max_seq_len': 8192,
                'image_max_pixels': 262144, 'max_assistant_tokens': 6144}
    identity_path = args.out / 'input_identity.json'
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError('Resumed model, processor, code or data identity changed')
    write(identity_path, identity)
    os.environ['QWEN_PIXEL_RUNTIME_ROOT'] = str(args.project / 'benchmarks/five_suite_20261128')
    from runtime_bootstrap import configure
    configure()
    code_root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(code_root), str(code_root / 'train')]
    import torch
    torch.set_num_threads(1)
    from transformers import AutoProcessor
    from run_pixel_sft import encode
    from pixel.oneshot_io import VERSION
    rows = [json.loads(x) for x in args.data.read_text().splitlines()]
    if len(rows) != base_manifest['training_rows'] or len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Frozen source count or unique IDs differ')
    spool = args.out / 'completed'
    spool.mkdir(exist_ok=True)
    local = threading.local()

    def one(pair):
        i, row = pair
        cache = spool / f'{i:08d}.json'
        if cache.exists():
            result = json.loads(cache.read_text())
            if result['index'] != i or result['id'] != row['id']:
                raise ValueError('Completed processor cache identity differs')
            return result
        if not hasattr(local, 'processor'):
            local.processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
            local.processor.image_processor.size = {'shortest_edge': 262144, 'longest_edge': 262144}
        result = {'index': i, 'id': row['id'], 'status': 'excluded'}
        try:
            batch = encode(local.processor, row, 'cpu', True, 8192, 1., 1.)
            if batch is None:
                result['reason'] = 'context_overflow'
            else:
                count = int((batch['labels'] != -100).sum())
                result.update(context_tokens=int(batch['input_ids'].shape[1]), assistant_tokens=count,
                              processor_class=type(local.processor).__name__)
                if 0 < count <= 6144:
                    result['status'] = 'eligible'
                else:
                    result['reason'] = 'assistant_output_budget'
                del batch
        except Exception as error:
            result.update(reason='processor_error', error_type=type(error).__name__, error=str(error)[:500])
        write(cache, result)
        return result

    started = time.time()
    results = {}
    first = one((0, rows[0]))
    results[0] = first
    print('PROCESSOR_FIRST_RESULT ' + json.dumps(first), flush=True)
    if first.get('status') != 'eligible':
        raise ValueError('First frozen training example failed processor canary; inspect before full audit')
    counts = collections.Counter([first['status']])
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(one, (i, row)) for i, row in enumerate(rows) if i]
        for future in as_completed(futures):
            value = future.result()
            results[value['index']] = value
            counts[value['status']] += 1
            if len(results) % 250 == 0:
                progress = {'state': 'running', 'processed': len(results), 'input_rows': len(rows),
                            'counts': dict(counts), 'elapsed_seconds': time.time() - started}
                write(args.out / 'status.json', progress)
                print(json.dumps(progress), flush=True)
    if len(results) != len(rows) or sha(args.data) != data_sha:
        raise ValueError('Incomplete audit or changed frozen source')
    if {f.name: sha(f) for f in args.model.iterdir()
            if f.is_file() and f.suffix in ('.json', '.jinja')} != processor_files:
        raise ValueError('Processor assets changed during audit')
    eligible = []
    with (args.out / 'audit.jsonl').open('w') as f:
        for i, row in enumerate(rows):
            value = results[i]
            f.write(json.dumps(value, ensure_ascii=False) + '\n')
            if value['status'] == 'eligible':
                eligible.append({**row, 'meta': {**row['meta'],
                    'base_assistant_tokens': row['meta']['assistant_tokens'],
                    'assistant_tokens': value['assistant_tokens'], 'budget_model_id': args.model_id}})
    with (args.out / 'train.jsonl').open('w') as f:
        for row in eligible:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    manifest = {**identity, 'state': 'audit_complete', 'serializer': VERSION,
                'input_rows': len(rows), 'training_rows': len(eligible),
                'all_tests_protected': True, 'final_frozen': True,
                'train_sha256': sha(args.out / 'train.jsonl'), 'counts': dict(counts),
                'exclusions': dict(collections.Counter(v['reason'] for v in results.values() if v['status'] == 'excluded')),
                'one_pass_assistant_tokens': sum(r['meta']['assistant_tokens'] for r in eligible),
                'base_training_unchanged': True, 'training_started': False,
                'model_weights_loaded': False, 'no_teacher_or_judge_calls': True,
                'elapsed_seconds': time.time() - started}
    write(args.out / 'manifest.json', manifest)
    write(args.out / 'status.json', manifest)
    print(json.dumps(manifest), flush=True)


if __name__ == '__main__':
    main()
