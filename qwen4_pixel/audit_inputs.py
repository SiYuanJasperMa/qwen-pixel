"""CPU-only native encoding audit; frozen rows are never truncated or filtered."""
import argparse
from collections import Counter
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from qwen4_pixel.io import configure, encode, sha, write

_processor = None
_initialization_error = None
_runtime_versions = None


def initialize(model, runtime, pixel_budget):
    global _processor, _initialization_error, _runtime_versions
    try:
        if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
            raise ValueError('This audit must hide all CUDA devices')
        configure(runtime)
        import torch
        import transformers
        torch.set_num_threads(1)
        _processor = transformers.AutoProcessor.from_pretrained(
            model, trust_remote_code=True, local_files_only=True)
        _processor.image_processor.size = {
            'shortest_edge': pixel_budget, 'longest_edge': pixel_budget}
        _runtime_versions = {'torch': str(torch.__version__),
                             'transformers': transformers.__version__,
                             'processor': type(_processor).__name__}
        if torch.cuda.is_initialized():
            raise RuntimeError('Processor unexpectedly initialized CUDA')
    except Exception as error:
        _initialization_error = f'{type(error).__name__}: {error}'


def inspect(item):
    index, row, context_limit, output_limit = item
    result = {'index': index, 'id': row.get('id'), 'worker_pid': os.getpid()}
    if _initialization_error:
        return {**result, 'status': 'initialization_error',
                'error': _initialization_error}
    try:
        import torch
        # The exact training encoder verifies the inference prefix and masks it.
        # Lift its length gate solely to measure overflowing rows unchanged.
        batch = encode(_processor, row, supervised=True, max_length=sys.maxsize)
        ids, labels = batch['input_ids'], batch['labels']
        total = int(ids.shape[1])
        prompt = int(labels.eq(-100).sum())
        assistant = total - prompt
        contiguous_mask = bool(labels[:, :prompt].eq(-100).all())
        suffix_matches = torch.equal(labels[:, prompt:], ids[:, prompt:])
        cpu_tensors = all(value.device.type == 'cpu' for value in batch.values()
                          if isinstance(value, torch.Tensor))
        if not contiguous_mask or not suffix_matches or not cpu_tensors:
            raise ValueError('Assistant-only labels or CPU device contract failed')
        if torch.cuda.is_initialized():
            raise RuntimeError('CUDA initialized during input encoding')
        return {**result, 'status': 'encoded', 'context_tokens': total,
                'runtime_versions': _runtime_versions,
                'prompt_tokens': prompt, 'assistant_tokens': assistant,
                'context_overflow': total > context_limit,
                'output_overflow': assistant > output_limit,
                'native_prefix_preserved': True, 'assistant_labels_valid': True,
                'cpu_tensors_only': True, 'cuda_initialized': False}
    except Exception as error:
        return {**result, 'status': 'encoding_error',
                'error': f'{type(error).__name__}: {error}'}


def distribution(values):
    if not values:
        return None
    values = sorted(values)
    return {'min': values[0], 'median': values[len(values) // 2],
            'p95': values[math.ceil(len(values) * .95) - 1],
            'p99': values[math.ceil(len(values) * .99) - 1],
            'max': values[-1], 'sum': sum(values)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--runtime', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--limit-rows', type=int, default=0,
                        help='Labelled CPU preflight; zero checks every frozen row')
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Audit output must be fresh; do not overwrite evidence')
    if not 1 <= args.workers <= 8:
        raise ValueError('Use one to eight bounded CPU workers')
    base = args.plan.resolve().parent
    plan = json.loads(args.plan.read_text())
    sft = plan['sft']
    data = Path(sft['data_file'])
    model = base / plan['model_directory']
    snapshot = json.loads((model / 'model_snapshot_complete.json').read_text())
    if (snapshot['model_id'] != plan['model_id']
            or snapshot['revision'] != plan['model_revision']
            or snapshot['weight_shards'] != 33
            or len(snapshot['weight_files_sha256']) != 33):
        raise ValueError('Pinned model identity or completed download receipt differs')
    observed_sha = sha(data)
    if observed_sha != sft['data_sha256']:
        raise ValueError('Frozen data SHA-256 differs')
    rows = [json.loads(line) for line in data.open() if line.strip()]
    if len(rows) != sft['rows'] or len({row['id'] for row in rows}) != len(rows):
        raise ValueError('Frozen dataset row count or unique IDs differ')
    if any('messages' in row for row in rows):
        raise ValueError('Expected source-only observation fields')
    total_rows = len(rows)
    if args.limit_rows:
        rows = rows[:args.limit_rows]
    os.environ.update(CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1',
                      TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
                      OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                      PYTHONDONTWRITEBYTECODE='1')
    configure(args.runtime)
    args.output.mkdir(parents=True)
    started = time.time()
    identity = {'model_id': plan['model_id'], 'model_revision': plan['model_revision'],
                'model_directory': str(model), 'data_file': str(data),
                'data_sha256': observed_sha, 'frozen_rows': total_rows,
                'requested_rows': len(rows), 'context_limit': sft['max_seq_len'],
                'actor_output_limit': plan['validation']['max_new_tokens'],
                'image_max_pixels': plan['validation']['image_max_pixels'],
                'workers': args.workers, 'model_weights_loaded': False,
                'model_forward_calls': 0, 'optimizer_updates': 0,
                'training_launched': False, 'gpu_devices_visible': 0,
                'source_only_observation': ['system', 'image', 'instruction'],
                'supervised_field': 'answer', 'rows_modified_or_filtered': False,
                'code_commit': CODE.name,
                'audit_script_sha256': sha(__file__),
                'encoder_sha256': sha(CODE / 'qwen4_pixel' / 'io.py'),
                'started_at': started}
    write(args.output / 'identity.json', identity)
    results = []
    ctx = mp.get_context('spawn')
    items = ((i, row, sft['max_seq_len'], plan['validation']['max_new_tokens'])
             for i, row in enumerate(rows))
    with (args.output / 'rows.jsonl').open('w', buffering=1) as output:
        with ctx.Pool(args.workers, initializer=initialize,
                      initargs=(str(model), str(args.runtime),
                                plan['validation']['image_max_pixels'])) as pool:
            for result in pool.imap_unordered(inspect, items, chunksize=8):
                output.write(json.dumps(result, ensure_ascii=False) + '\n')
                results.append(result)
                if len(results) % 200 == 0 or len(results) == len(rows):
                    progress = {'recorded': len(results), 'requested': len(rows),
                                'elapsed_seconds': time.time() - started,
                                'status': 'encoding', 'training_launched': False}
                    write(args.output / 'state.json', progress)
                    print(json.dumps(progress), flush=True)
    encoded = [row for row in results if row['status'] == 'encoded']
    errors = [row for row in results if row['status'] != 'encoded']
    context_over = [row for row in encoded if row['context_overflow']]
    output_over = [row for row in encoded if row['output_overflow']]
    data_unchanged = sha(data) == observed_sha
    entire_dataset = len(results) == total_rows and not args.limit_rows
    passes = not (errors or context_over or output_over) and data_unchanged
    summary = {**identity, 'finished_at': time.time(),
               'elapsed_seconds': time.time() - started,
               'recorded': len(results), 'encoded': len(encoded),
               'encoding_errors': len(errors),
               'error_types': dict(Counter(row['status'] for row in errors)),
               'runtime_versions': encoded[0]['runtime_versions'] if encoded else None,
               'context_overflows': len(context_over),
               'actor_output_overflows': len(output_over),
               'context_tokens': distribution([row['context_tokens'] for row in encoded]),
               'assistant_tokens': distribution([row['assistant_tokens'] for row in encoded]),
               'data_unchanged_after_audit': data_unchanged,
               'full_dataset_checked': entire_dataset,
               'preflight_only': bool(args.limit_rows),
               'input_budget_passed': passes if entire_dataset else None,
               'preflight_passed': passes if args.limit_rows else None,
               'rows_sha256': sha(args.output / 'rows.jsonl'),
               'status': 'complete' if passes else 'issues_found'}
    write(args.output / 'issues.json', {'encoding_errors': errors,
          'context_overflow_rows': context_over, 'output_overflow_rows': output_over})
    write(args.output / 'summary.json', summary)
    write(args.output / 'state.json', summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0 if passes else 2


if __name__ == '__main__':
    raise SystemExit(main())
