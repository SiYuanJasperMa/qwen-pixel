"""Generate only reserved cases using the unchanged original evaluator."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

sys.dont_write_bytecode = True


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--project', type=Path, required=True)
    p.add_argument('--partition', type=Path, required=True)
    args = p.parse_args()
    identity = read(args.partition)
    root = args.partition.parent.parent
    base = args.project / 'benchmarks/five_suite_20261128'
    if identity['parent_tasks_sha256'] != sha(base / 'inputs/editval200_v1/tasks.jsonl'):
        raise ValueError('Parent validation identity differs')
    tasks = args.partition.parent / 'tasks.jsonl'
    if sha(tasks) != identity['tasks_sha256']:
        raise ValueError('Partition cases changed')
    original = identity['original_eval_identity']
    if sha(Path(identity['fixed_eval_script'])) != original['script_sha256']:
        raise ValueError('Original evaluator code changed after reservation')
    if sha(Path(original['adapter']) / 'adapter_model.safetensors') != original['adapter_sha256']:
        raise ValueError('Reserved checkpoint weights changed')
    output = root / 'generated'
    command = [sys.executable, identity['fixed_eval_script'], '--backend', 'local',
               '--name', original['name'], '--model', original['model'], '--adapter', original['adapter'],
               '--gpu', str(identity['gpu']), '--generation-only', '--tasks', str(tasks), '--out', str(output)]
    print(json.dumps({'unchanged_original_evaluator_command': command}), flush=True)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', QWEN_PIXEL_PROJECT=str(args.project))
    worker_job = identity.get('worker_job_id', 'local')
    if not worker_job.replace('-', '').isalnum():
        raise ValueError('Invalid worker Job identity for GPU lock')
    lock = base / 'runtime' / ('parallel_editval_' + worker_job + '_gpu' + str(identity['gpu']) + '.lock')
    with lock.open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        deadline = time.time() + 172800
        while True:
            used = int(subprocess.check_output(['nvidia-smi', '--id=' + str(identity['gpu']),
                      '--query-gpu=memory.used', '--format=csv,noheader,nounits'], text=True).strip())
            if used < 1024:
                break
            if time.time() > deadline:
                raise TimeoutError('Reserved evaluation GPU unavailable')
            time.sleep(30)
        with (root / 'generation.log').open('ab') as log:
            child = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
            (root / 'child_generation.json').write_text(json.dumps({'pid': child.pid, 'command': command,
                'status': 'running', 'started': time.time()}, indent=2) + '\n')
            merged = set()
            while child.poll() is None:
                merge(identity, root, merged)
                time.sleep(2)
            merge(identity, root, merged)
        receipt = {'exit_code': child.returncode, 'merged': len(merged),
                   'scheduled': identity['scheduled'], 'model_calls_repeated': 0,
                   'partition_sha256': sha(args.partition), 'finished': time.time()}
        (root / 'generation_exit.json').write_text(json.dumps(receipt, indent=2) + '\n')
        if child.returncode or len(merged) != identity['scheduled']:
            raise RuntimeError('Partition incomplete; inspect saved answers and receipt before recovery')
        print(json.dumps(receipt), flush=True)


def merge(identity, root, merged):
    for case_id in identity['case_ids']:
        if case_id in merged:
            continue
        source = root / 'generated/cases' / case_id
        if not (source / 'result.json').exists():
            continue
        actual = read(source / 'result.json')
        if actual.get('image'):
            image = Path(actual['image'])
            if not image.is_file() or not image.resolve().is_relative_to((root / 'generated').resolve()):
                raise ValueError('Saved partition output missing or outside its owned directory')
        destination = Path(identity['original_run']) / 'cases' / case_id
        reserved = read(destination / 'result.json')
        if reserved['status'] != 'reserved_parallel_generation':
            if (reserved.get('parallel_manifest_sha256') == sha(root / 'inputs/manifest.json')
                    and all(reserved.get(key) == value for key, value in actual.items())):
                merged.add(case_id)
                continue
            raise ValueError('Do not overwrite an existing actual model response')
        if reserved.get('reservation_id') != identity['reservation_id']:
            raise ValueError('Reserved case belongs to another partition')
        if actual['source_sha256'] != reserved['source_sha256'] or actual['instruction'] != reserved['instruction']:
            raise ValueError('Generated partition input differs from its original case')
        # Raw answers/programs stay in the private generation directory. A
        # scorer holding an old reservation must never mistake their later
        # arrival for a completed answer without an image.
        actual['parallel_manifest_sha256'] = reserved['parallel_manifest_sha256']
        actual['parallel_case_directory'] = str(source)
        temporary = destination / 'parallel_result.tmp'
        temporary.write_text(json.dumps(actual, indent=2) + '\n')
        temporary.replace(destination / 'result.json')
        merged.add(case_id)


if __name__ == '__main__':
    main()
