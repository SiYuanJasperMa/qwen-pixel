"""Execute each saved Qwen4 completion once in the frozen CPU environment."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import time

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / 'scripts'))
sys.path.insert(0, str(CODE / 'benchmarks/five_suite_20261128'))
from qwen4_pixel.evaluate_benchmarks import execute
from qwen4_pixel.io import authorization, write


def read(path):
    return json.loads(path.read_bytes()) if path.is_file() else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--interval', type=float, default=5)
    args = parser.parse_args()
    plan = read(args.plan)
    authorization(plan['project'], 'zero_shot')
    root = Path(plan['root'])
    raw = (root / 'inputs/tasks.jsonl').read_bytes()
    if hashlib.sha256(raw).hexdigest() != plan['tasks_sha256']:
        raise ValueError('Frozen task cohort changed')
    tasks = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if len(tasks) != 500 or len({t['id'] for t in tasks}) != 500:
        raise ValueError('Expected 500 unique frozen cases')
    output = root / 'generation/Qwen4-35B-A3B'
    identity = read(output / 'eval_run.json')
    if (not identity or identity['tasks_sha256'] != plan['tasks_sha256']
            or identity['case_ids'] != [t['id'] for t in tasks]
            or identity['name'] != 'Qwen4-35B-A3B'
            or identity['stage'] != 'generate'):
        raise ValueError('Saved generation identity does not match the frozen cohort')
    runtime = root / 'runtime/qwen4_cpu_execution_v1'
    runtime.mkdir(parents=True, exist_ok=True)
    previous = None
    inflight = {}

    def run_one(task):
        case = output / 'cases' / task['id']
        answer = (case / 'visible_answer.txt').read_bytes()
        meta = read(case / 'call_metadata.json')
        if meta.get('finish_reason') not in {'stop', 'length'}:
            raise ValueError('Completion terminal reason is unknown')
        marker = case / 'execution_started.json'
        try:
            fd = os.open(marker, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            return 'previous_execution_pending'
        with os.fdopen(fd, 'w') as stream:
            json.dump({'at': time.time(), 'answer_sha256': hashlib.sha256(answer).hexdigest(),
                       'python': sys.version.split()[0], 'model_calls': 0}, stream)
        return execute(task, case, answer.decode(), meta, identity['name'], identity['backend'])

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        while True:
            for case_id, future in list(inflight.items()):
                if future.done():
                    future.result()
                    del inflight[case_id]
            statuses = {}
            saved = resolved = pending_previous = 0
            for task in tasks:
                case = output / 'cases' / task['id']
                result = read(case / 'result.json')
                if result:
                    if (result.get('id') != task['id']
                            or result.get('model') != identity['name']
                            or result.get('source_sha256') != task['source_sha256']):
                        raise ValueError('Execution result identity mismatch: ' + task['id'])
                    status = result['status']
                    statuses[status] = statuses.get(status, 0) + 1
                    resolved += status in {'generated', 'method_failure'}
                    continue
                if task['id'] in inflight:
                    continue
                if (case / 'execution_started.json').exists():
                    pending_previous += 1
                    continue
                meta = read(case / 'call_metadata.json')
                if not meta or not (case / 'visible_answer.txt').is_file():
                    continue
                if (case / 'input_mismatch.json').exists():
                    raise ValueError('Native input identity mismatch: ' + task['id'])
                if meta.get('finish_reason') not in {'stop', 'length'}:
                    continue
                saved += 1
                if len(inflight) < args.workers:
                    inflight[task['id']] = pool.submit(run_one, task)
            summary = {'scheduled': 500, 'resolved': resolved, 'statuses': statuses,
                       'inflight': len(inflight), 'pending_previous_execution': pending_previous,
                       'saved_waiting': saved, 'model_calls': 0, 'complete': resolved == 500,
                       'updated_at': time.time(), 'python': sys.version.split()[0]}
            write(runtime / 'summary.json', summary)
            current = (resolved, len(inflight), pending_previous, tuple(sorted(statuses.items())))
            if current != previous:
                print(json.dumps(summary), flush=True)
                previous = current
            if resolved == 500:
                write(runtime / 'exit.json', {'exit_code': 0, 'finished_at': time.time()})
                return
            producer = read(Path(plan['qwen4_runtime']['lifecycle']))
            if producer and producer['status'] in {'failed', 'complete'} and not inflight:
                write(runtime / 'exit.json', {'exit_code': 2, 'finished_at': time.time(),
                                             'reason': 'Producer ended with unresolved executions',
                                             'resolved': resolved})
                raise SystemExit(2)
            time.sleep(args.interval)


if __name__ == '__main__':
    main()
