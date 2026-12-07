"""Execute completed, saved single-call replies while vLLM continues generating.

This CPU-only consumer never calls a model or writes generation stage markers.
The generator publishes call_metadata.json last, after its input-ID check.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time

CODE = Path(__file__).resolve().parents[1]
for directory in [CODE, CODE / 'scripts', CODE / 'benchmarks/five_suite_20261128']:
    sys.path.insert(0, str(directory))
from qwen4_pixel.io import sha, write
from qwen4_pixel.evaluate_benchmarks import execute

PROTOCOL = 'radar_official_source_only_single_completion_8192_v1'
TERMINAL = {'generated', 'method_failure'}


def read(path):
    return json.loads(path.read_text()) if path.is_file() else None


def validate_cohort(tasks_file, output, name, expected):
    tasks = [json.loads(line) for line in tasks_file.read_text().splitlines() if line.strip()]
    run = read(output / 'eval_run.json')
    if len(tasks) != expected or len({t['id'] for t in tasks}) != expected:
        raise ValueError('Frozen unique-case denominator changed')
    if not run or run.get('name') != name or run.get('tasks_sha256') != sha(tasks_file):
        raise ValueError('Saved generation belongs to a different model or task cohort')
    if run.get('case_ids') != [t['id'] for t in tasks] or run.get('scheduled') != expected:
        raise ValueError('Saved generation case identity changed')
    required = {'protocol': PROTOCOL, 'backend': 'vllm', 'outputs_per_case': 1,
                'max_new_tokens': 8192, 'max_model_len': 16384,
                'image_max_pixels': 262144, 'temperature': 0, 'no_target_input': True}
    if any(run.get(k) != v for k, v in required.items()):
        raise ValueError('Saved generation differs from the frozen single-call protocol')
    return tasks


def completed_reply(task, case):
    marker = case / 'call_metadata.json'
    if not marker.is_file():
        return None
    try:
        meta = read(marker)
        identity = read(case / 'input_identity.json')
        started = read(case / 'call_started.json')
        tokens = read(case / 'raw_token_ids.json')
        text = (case / 'visible_answer.txt').read_text()
    except (FileNotFoundError, json.JSONDecodeError):
        return None  # A partially visible write is pending, never a failed case.
    if (case / 'input_mismatch.json').exists():
        raise ValueError('Generator reported a native input mismatch')
    if not identity or identity.get('native_input_sha256') != task['source_sha256']:
        raise ValueError('Saved source identity mismatch')
    if not started or started.get('calls') != 1:
        raise ValueError('Single-call identity is unverified')
    if meta.get('finish_reason') not in {'stop', 'length'}:
        return None
    if (meta.get('truncated') != (meta['finish_reason'] == 'length')
            or not isinstance(tokens, list) or meta.get('output_tokens') != len(tokens)
            or meta.get('input_tokens') != identity.get('native_expanded_input_tokens')):
        raise ValueError('Saved completion metadata mismatch')
    if sha(task['image']) != task['source_sha256']:
        raise ValueError('Frozen source bytes changed')
    meta = dict(meta, saved_answer_sha256=hashlib.sha256(text.encode()).hexdigest(),
                saved_metadata_sha256=sha(marker))
    return text, meta


def consume(task, output, name):
    case = output / 'cases' / task['id']
    old = read(case / 'result.json')
    if old:
        if any(old.get(k) != task[k] for k in ['id', 'source_sha256', 'instruction']):
            raise ValueError('Existing execution belongs to a different input')
        if old.get('model') != name or old.get('protocol') != PROTOCOL:
            raise ValueError('Existing execution belongs to a different model or protocol')
        if old.get('status') in TERMINAL:
            if old['status'] == 'generated' and not Path(old.get('image') or '').is_file():
                raise ValueError('Previously executed output is missing')
            return 'skipped'
        if time.time() - old.get('finished_at', time.time()) < 120:
            return 'pending'
        attempts = case / 'execution_attempts'
        if len(list(attempts.glob('*/result.json'))) >= 2:
            return 'pending'
    reply = completed_reply(task, case)
    if reply is None:
        return 'pending'
    if old:
        archive = case / 'execution_attempts' / str(time.time_ns())
        archive.mkdir(parents=True)
        (case / 'result.json').replace(archive / 'result.json')
    return execute(task, case, *reply, name, 'vllm')


def sweep(tasks, output, name, workers=8):
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(consume, task, output, name) for task in tasks]
        for future in as_completed(futures):
            future.result()
    statuses = Counter()
    recorded = 0
    generated = 0
    for task in tasks:
        case = output / 'cases' / task['id']
        generated += (case / 'call_metadata.json').is_file()
        record = read(case / 'result.json')
        if record:
            statuses[record['status']] += 1
            recorded += 1
    resolved = sum(statuses[s] for s in TERMINAL)
    summary = {'name': name, 'scheduled': len(tasks), 'generated': generated,
               'recorded': recorded, 'resolved': resolved, 'statuses': dict(statuses),
               'complete': resolved == len(tasks), 'execution_complete': resolved == len(tasks),
               'quality_evaluation_complete': False, 'updated_at': time.time(),
               'script_sha256': sha(__file__), 'stage': 'stream_execute'}
    write(output / 'execution_summary.json', summary)
    if summary['complete']:
        write(output / 'execution_exit.json', {'exit_code': 0, 'stage': 'stream_execute',
                                             'scheduled': len(tasks), 'resolved': resolved,
                                             'finished_at': time.time()})
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--tasks', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--name', required=True)
    p.add_argument('--runtime', type=Path, required=True)
    p.add_argument('--expected-count', type=int, default=500)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--interval', type=int, default=15)
    p.add_argument('--once', action='store_true')
    args = p.parse_args()
    if not str(args.runtime.resolve()).startswith('/mnt/bn/'):
        raise ValueError('Runtime must use cloud storage')
    args.runtime.mkdir(parents=True, exist_ok=True)
    temporary = args.runtime / 'tmp'
    temporary.mkdir(exist_ok=True)
    os.environ.update(CUDA_VISIBLE_DEVICES='', TMPDIR=str(temporary),
                      QWEN_PIXEL_EXEC_SLOT_DIR=str(args.runtime / 'execution_slots'),
                      QWEN_PIXEL_EXEC_SLOTS=str(args.workers), OMP_NUM_THREADS='1',
                      OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
    tasks = validate_cohort(args.tasks, args.output, args.name, args.expected_count)
    with (args.output / '.stream_execution.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('A stream executor already owns this model')
        while True:
            summary = sweep(tasks, args.output, args.name, args.workers)
            print(json.dumps(summary), flush=True)
            if summary['complete'] or args.once:
                break
            time.sleep(args.interval)


if __name__ == '__main__':
    main()
