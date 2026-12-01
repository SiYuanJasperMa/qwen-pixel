"""Assign disjoint cases to a second GPU without replacing completed answers."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid

sys.dont_write_bytecode = True


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def process(pid):
    root = Path('/proc') / str(pid)
    fields = (root / 'stat').read_text().rsplit(')', 1)[1].split()
    return {'start_ticks': fields[19], 'state': fields[0],
            'argv': (root / 'cmdline').read_bytes().decode().rstrip('\0').split('\0')}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--project', type=Path, required=True)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--runner-pid', type=int, required=True)
    p.add_argument('--fixed-eval-script', type=Path, required=True)
    p.add_argument('--start-index', type=int, default=120)
    p.add_argument('--end-index', type=int, default=200)
    p.add_argument('--gpu', type=int, default=7)
    p.add_argument('--attempt', type=int, default=1)
    p.add_argument('--reserve-only', action='store_true',
                   help='Reserve on the original evaluator host; launch the returned worker command separately.')
    p.add_argument('--worker-job-id', default=None,
                   help='Explicit destination Job ID for a cross-job worker; requires --reserve-only.')
    p.add_argument('--worker-hardware', default=None,
                   help='Observed worker GPU hardware, recorded as provenance only.')
    args = p.parse_args()
    if args.worker_job_id and not args.reserve_only:
        raise ValueError('Cross-job workers must be launched explicitly on their bound destination Job')
    base = args.project / 'benchmarks/five_suite_20261128'
    original = read(args.run / 'eval_run.json')
    ready = read(args.run / 'model_ready.json')
    tasks_path = base / 'inputs/editval200_v1/tasks.jsonl'
    frozen = read(tasks_path.parent / 'manifest.json')
    if original['tasks_sha256'] != sha(tasks_path) or sha(tasks_path) != frozen['tasks_sha256']:
        raise ValueError('Parent validation set differs')
    if original['script_sha256'] != sha(args.fixed_eval_script) or not original['generation_only']:
        raise ValueError('Fixed generation-only evaluator differs')
    if ready['adapter_sha256'] != sha(Path(original['adapter']) / 'adapter_model.safetensors'):
        raise ValueError('Checkpoint identity changed')
    before = process(args.runner_pid)
    if str(args.run) not in before['argv'] or '--generation-only' not in before['argv']:
        raise ValueError('Target PID is not the original checkpoint evaluator')
    if str(args.fixed_eval_script) not in before['argv']:
        raise ValueError('PID code differs from the pinned evaluator')
    rows = [json.loads(line) for line in tasks_path.read_text().splitlines()]
    selected = rows[args.start_index:args.end_index]
    if not selected or not 0 <= args.start_index < args.end_index <= len(rows):
        raise ValueError('Invalid validation partition')
    root = base / 'runs/editval_parallel_v1' / args.run.name / ('attempt_' + str(args.attempt))
    if root.exists():
        raise ValueError('Existing partition state must be inspected, not submitted again')
    root.mkdir(parents=True)
    source = root / 'inputs'
    source.mkdir()
    tasks = source / 'tasks.jsonl'
    tasks.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in selected))
    identity = {'parent_tasks_sha256': sha(tasks_path), 'tasks_sha256': sha(tasks),
                'case_ids': [row['id'] for row in selected], 'scheduled': len(selected),
                'original_run': str(args.run), 'original_eval_identity': original,
                'fixed_eval_script': str(args.fixed_eval_script), 'gpu': args.gpu,
                'reservation_id': uuid.uuid4().hex,
                'scope': 'Disjoint original cases; fixed original code/weights/prompt/budget; no editing repair'}
    if args.worker_job_id:
        identity.update(worker_job_id=args.worker_job_id, worker_hardware=args.worker_hardware)
    write(source / 'manifest.json', identity)
    staged = root / 'reservation_records'
    staged.mkdir()
    for task in selected:
        write(staged / (task['id'] + '.json'), {'id': task['id'], 'model': original['name'],
            'source_sha256': task['source_sha256'], 'instruction': task['instruction'],
            'source_group': task['source_group'], 'status': 'reserved_parallel_generation',
            'parallel_manifest_sha256': sha(source / 'manifest.json'),
            'reservation_id': identity['reservation_id'],
            'completed_response_evidence': False})
    def check_idle_execution_stage():
        unfinished = [folder for folder in (args.run / 'cases').iterdir()
                      if folder.is_dir() and not (folder / 'result.json').exists()]
        if any((folder / 'visible_answer.txt').exists() or (folder / 'program.py').exists() for folder in unfinished):
            raise ValueError('Evaluator is executing/scoring a saved answer; do not suspend its execution deadline')
        if len(unfinished) > 1:
            raise ValueError('Ambiguous original in-flight case')
        return [folder.name for folder in unfinished]
    check_idle_execution_stage()
    if staged.stat().st_dev != (args.run / 'cases').stat().st_dev:
        raise ValueError('Atomic reservation records must share the original output filesystem')
    linked = []
    stopped = False
    receipt = {'status': 'preparing', 'runner_pid': args.runner_pid,
               'runner_start_ticks': before['start_ticks'], 'cases': identity['case_ids']}
    try:
        os.kill(args.runner_pid, signal.SIGSTOP)
        stopped = True
        deadline = time.monotonic() + 2
        while process(args.runner_pid)['state'] not in ('T', 't'):
            if time.monotonic() > deadline:
                raise TimeoutError('Original evaluator did not suspend')
            time.sleep(.02)
        inflight = check_idle_execution_stage()
        stopped_at = time.monotonic()
        receipt.update(inflight_case_preserved=inflight, suspended_state='T')
        for task in selected:
            if time.monotonic() - stopped_at > 15:
                raise TimeoutError('Case reservation exceeded the brief suspension budget')
            folder = args.run / 'cases' / task['id']
            if folder.exists():
                raise ValueError('A selected case is already owned by the original evaluator')
            folder.mkdir()
            destination = folder / 'result.json'
            os.link(staged / (task['id'] + '.json'), destination)
            linked.append(destination)
        receipt.update(status='reserved', suspension_seconds=time.monotonic() - stopped_at,
                       reservation_manifest_sha256=sha(source / 'manifest.json'))
    except Exception:
        # Only remove our bookkeeping records; completed answers never enter
        # this rollback because the original evaluator is still suspended.
        for file in linked:
            if read(file).get('reservation_id') == identity['reservation_id']:
                file.unlink()
                file.parent.rmdir()
        raise
    finally:
        if stopped:
            current = process(args.runner_pid)
            if current['start_ticks'] != before['start_ticks']:
                raise RuntimeError('PID identity changed; do not signal another process')
            os.kill(args.runner_pid, signal.SIGCONT)
            receipt['resume_requested'] = True
            write(root / 'coordination_receipt.json', receipt)
    after = process(args.runner_pid)
    receipt.update(resumed_state=after['state'], runner_identity_unchanged=after['start_ticks'] == before['start_ticks'])
    write(root / 'coordination_receipt.json', receipt)
    command = [sys.executable, str(Path(__file__).with_name('managed_process.py')),
               '--state', str(root / 'worker_lifecycle.json'), '--', sys.executable, '-u',
               str(Path(__file__).with_name('run_editval_shard.py')), '--project', str(args.project),
               '--partition', str(source / 'manifest.json')]
    print(json.dumps({'partition_reserved': receipt, 'worker_launcher': command}), flush=True)
    if not args.reserve_only:
        subprocess.run(command, check=True)


if __name__ == '__main__':
    main()
