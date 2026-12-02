"""Evaluate a completed FSDP checkpoint using the frozen single-completion protocol."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.dont_write_bytecode = True


def read(path):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return {}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 ** 2), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--project', type=Path, required=True)
    p.add_argument('--training-run', type=Path, required=True)
    p.add_argument('--checkpoint-name', default='checkpoint-20120')
    p.add_argument('--eval-script', type=Path, required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--worker-job', required=True)
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--wait-seconds', type=int, default=86400)
    args = p.parse_args()
    base = args.project / 'benchmarks/five_suite_20261128'
    if sha(args.eval_script) != '30903da6163f36da61fd629da1b11f06e8e51ee8ed5f1252169ece1bca508c15':
        raise ValueError('Frozen evaluator code differs')
    checkpoint = args.training_run / args.checkpoint_name
    status = base / 'runs/fsdp_two_epoch_eval_watch_status_v1.json'
    deadline = time.time() + args.wait_seconds
    while True:
        summary = read(args.training_run / 'summary.json')
        if (summary.get('completed') is True and summary.get('checkpoint') == str(checkpoint)
                and (checkpoint / 'training_state.pt').is_file()):
            break
        if time.time() > deadline:
            raise TimeoutError('Completed two-epoch FSDP checkpoint not available')
        write(status, {'phase': 'waiting_checkpoint', 'checkpoint': str(checkpoint),
                       'updated': time.time(), 'watcher_sha256': sha(__file__)})
        time.sleep(15)
    sys.path.insert(0, str(args.eval_script.parent))
    os.environ['QWEN_PIXEL_RUNTIME_ROOT'] = str(base)
    from runtime_bootstrap import configure
    configure()
    import torch
    saved = torch.load(checkpoint / 'training_state.pt', map_location='cpu', weights_only=False, mmap=True)
    if sha(checkpoint / 'adapter_model.safetensors') != saved['weights_sha256']:
        raise ValueError('Final checkpoint weights/state mismatch')
    config = read(checkpoint / 'run_state.json')
    if config['arguments']['model'] != args.model:
        raise ValueError('Final checkpoint model differs from requested model')
    dataset = Path(config['arguments']['data'])
    frozen = read(dataset.parent / 'manifest.json')
    if frozen['train_sha256'] != '1622eaa7d7b0058d2ba1c6f720c969af9ac642fbdd17284c2996429171a5105f':
        raise ValueError('Requested frozen training version differs')
    if saved['data_sha256'] != frozen['train_sha256'] or sha(dataset) != frozen['train_sha256']:
        raise ValueError('Final checkpoint supervision differs')
    exposure = saved['optimized_sample_occurrences'] / frozen['training_rows']
    if exposure != 2.0 or summary['world_size'] != 8:
        raise ValueError('Requested two-epoch eight-GPU checkpoint identity differs')
    tasks = base / 'inputs/editval200_v1/tasks.jsonl'
    task_manifest = read(tasks.parent / 'manifest.json')
    if sha(tasks) != task_manifest['tasks_sha256']:
        raise ValueError('Validation tasks changed')
    virtual_step = saved['optimized_sample_occurrences'] // 2
    name = f'SFT-{Path(args.model).name}-{args.training_run.parent.name}-e2.00-step{virtual_step}'
    out = base / 'runs/editval200_v1' / name
    if out.exists():
        raise ValueError('Existing evaluation state must be inspected before launching')
    out.mkdir(parents=True)
    write(out / 'checkpoint_source.json', {'checkpoint': str(checkpoint), 'step': virtual_step,
        'optimizer_step': saved['step'], 'dataset_passes': exposure,
        'training_rows': frozen['training_rows'], 'training_data_sha256': saved['data_sha256'],
        'adapter_sha256': saved['weights_sha256'], 'code_commit': '8d73a2730285de5a12ad28420454c6bba4ef2f68'})
    lock_path = base / 'runtime' / f'parallel_editval_{args.worker_job}_gpu{args.gpu}.lock'
    with lock_path.open('a+') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        while True:
            used = int(subprocess.check_output(['nvidia-smi', f'--id={args.gpu}',
                       '--query-gpu=memory.used', '--format=csv,noheader,nounits'], text=True).strip())
            if used < 1024:
                break
            if time.time() > deadline:
                raise TimeoutError('Final checkpoint evaluation GPU unavailable')
            write(status, {'phase': 'waiting_gpu', 'checkpoint': str(checkpoint), 'gpu': args.gpu,
                           'updated': time.time()})
            time.sleep(15)
        command = [sys.executable, str(args.eval_script), '--backend', 'local', '--name', name,
                   '--model', args.model, '--adapter', str(checkpoint), '--gpu', str(args.gpu),
                   '--generation-only', '--tasks', str(tasks), '--out', str(out)]
        print(json.dumps({'fixed_evaluation_command': command}), flush=True)
        with (out / 'generation.log').open('ab') as log:
            child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            write(status, {'phase': 'generation_started', 'pid': child.pid, 'command': command,
                           'checkpoint': str(checkpoint), 'updated': time.time()})
            code = child.wait()
        write(out / 'generation_exit.json', {'exit_code': code, 'finished': time.time()})
        write(status, {'phase': 'generation_exited', 'exit_code': code, 'updated': time.time()})
        if code:
            raise RuntimeError('Final checkpoint evaluation failed; preserve answers before recovery')


if __name__ == '__main__':
    main()
