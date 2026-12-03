"""Stop only the owned full-SFT workers after a complete requested checkpoint.

The training Job stays alive. The exported model is validated before workers are
stopped; the original trainer lifecycle and any late steps are preserved.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time

sys.dont_write_bytecode = True


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def belongs_to_training(argv, trainer, output):
    return (trainer in argv and '--output' in argv
            and argv.index('--output') + 1 < len(argv)
            and argv[argv.index('--output') + 1] == output)


def validate_checkpoint(folder, step, data_sha, expected_tensor_bytes):
    folder = Path(folder)
    marker = read(folder / 'checkpoint_complete.json')
    identity = read(folder / 'training_identity.json')
    index = read(folder / 'model.safetensors.index.json')
    if not (marker.get('step') == step and marker.get('full_model') is True
            and marker.get('includes_vision') is True):
        raise ValueError('Requested complete full-model marker is missing or mismatched')
    if not (identity.get('step') == step and identity.get('data_sha256') == data_sha
            and identity.get('world_size') == 8 and identity.get('dataset_rows') == 20120
            and identity.get('optimized_sample_occurrences') == step * 8
            and identity.get('export_dtype') == 'bfloat16'
            and identity.get('all_parameters_trainable') is True
            and identity.get('initialized_from_adapter') is False):
        raise ValueError('Checkpoint identity does not match the frozen full-SFT run')
    if index.get('metadata', {}).get('total_size') != expected_tensor_bytes:
        raise ValueError('Checkpoint tensor bytes differ from the native full model')
    mapping = index.get('weight_map', {})
    files = set(mapping.values())
    hashes = identity.get('weight_files_sha256', {})
    if len(files) != 13 or set(hashes) != files:
        raise ValueError('Expected all 13 recorded weight shards')
    for name in files:
        path = folder / name
        if (path.parent.resolve() != folder.resolve() or not name.endswith('.safetensors')
                or not path.is_file() or path.stat().st_size <= 0
                or len(hashes[name]) != 64):
            raise ValueError('Invalid or missing full-model shard: ' + name)
    return {'step': step, 'dataset_passes': identity['optimized_sample_occurrences'] / 20120,
            'weight_shards': len(files), 'tensor_count': len(mapping),
            'tensor_bytes': expected_tensor_bytes, 'data_sha256': data_sha,
            'marker_sha256': hashlib.sha256((folder / 'checkpoint_complete.json').read_bytes()).hexdigest(),
            'identity_sha256': hashlib.sha256((folder / 'training_identity.json').read_bytes()).hexdigest(),
            'index_sha256': hashlib.sha256((folder / 'model.safetensors.index.json').read_bytes()).hexdigest(),
            'resumable_training_state': marker.get('resumable_training_state') is True,
            'full_weight_bytes_rehashed': False}


def current_workers(trainer, output, excluded):
    result = {}
    for path in Path('/proc').iterdir():
        if not path.name.isdigit() or int(path.name) in excluded:
            continue
        try:
            argv = (path / 'cmdline').read_bytes().decode().rstrip('\0').split('\0')
            if not belongs_to_training(argv, trainer, output):
                continue
            env = (path / 'environ').read_bytes().split(b'\0')
            ranks = [int(v[5:]) for v in env if v.startswith(b'RANK=')]
            if len(ranks) == 1:
                if ranks[0] in result:
                    raise RuntimeError('Duplicate owned training rank')
                result[ranks[0]] = int(path.name)
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    return result


def last_metric(path):
    with Path(path).open('rb') as stream:
        stream.seek(0, 2)
        size = stream.tell()
        stream.seek(max(0, size - 8192))
        lines = stream.read().decode().splitlines()
    return json.loads(lines[-1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, required=True)
    args = parser.parse_args()
    manifest = read(args.manifest)
    training = read(manifest['training_manifest'])
    folder = Path(training['train_output'])
    target = manifest['target_step']
    if target != 5030 or training['run_name'] != manifest['run_name']:
        raise ValueError('This controller only handles the explicitly requested two-epoch boundary')
    lifecycle_path = Path(training['train_lifecycle'])
    state_path = Path(manifest['state_path'])
    receipt_path = folder / 'user_stop_receipt.json'
    if state_path.exists() or receipt_path.exists():
        raise ValueError('Existing stop receipt; inspect before launching another controller')
    trainer = training['train_command'][training['train_command'].index('--nproc_per_node=8') + 1]
    life = read(lifecycle_path)
    excluded = {life['supervisor_pid'], life['child_pid']}
    workers = current_workers(trainer, str(folder), excluded)
    if set(workers) != set(range(8)) or life['status'] != 'running':
        raise ValueError('Expected all eight owned training ranks')
    write(state_path, {'status': 'armed', 'target_step': target,
        'run_name': training['run_name'], 'worker_pids': workers,
        'last_observed_step': last_metric(folder / 'metrics.jsonl')['step'], 'updated': time.time()})
    print(json.dumps({'STOP_CONTROLLER_ARMED': True, 'target_step': target, 'workers': workers}), flush=True)
    deadline = time.monotonic() + manifest.get('deadline_seconds', 43200)
    target_folder = folder / ('checkpoint-' + str(target))
    while time.monotonic() < deadline:
        life = read(lifecycle_path)
        if life['status'] not in ['running', 'starting']:
            raise RuntimeError('Training exited before a verified user stop: ' + str(life.get('exit_code')))
        if not (target_folder / 'checkpoint_complete.json').exists():
            time.sleep(.05 if target_folder.exists() else 1.)
            continue
        verified = validate_checkpoint(target_folder, target,
            training['training_data_sha256'], manifest['expected_tensor_bytes'])
        workers = current_workers(trainer, str(folder), excluded)
        if set(workers) != set(range(8)):
            raise RuntimeError('Owned worker identities changed at the stop boundary')
        stopped = []
        try:
            for rank in sorted(workers):
                pid = workers[rank]
                argv = (Path('/proc') / str(pid) / 'cmdline').read_bytes().decode().rstrip('\0').split('\0')
                if not belongs_to_training(argv, trainer, str(folder)):
                    raise RuntimeError('PID identity changed before the stop signal')
                os.kill(pid, signal.SIGSTOP)
                stopped.append(pid)
            observed = last_metric(folder / 'metrics.jsonl')
            write(state_path, {'status': 'stopping_after_complete_checkpoint', 'target_step': target,
                'actual_last_logged_step': observed['step'], 'checkpoint': verified,
                'worker_pids': workers, 'updated': time.time()})
            for pid in stopped:
                os.kill(pid, signal.SIGTERM)
            launcher = life['child_pid']
            path = Path('/proc') / str(launcher) / 'cmdline'
            if path.exists():
                actual = path.read_bytes().decode().rstrip('\0').split('\0')
                command = training['train_command']
                start = command.index('/mnt/bn/embodied-lf3/masiyuan/v2en_repro/.venv_known_good_sft/bin/python')
                if actual != command[start:]:
                    raise RuntimeError('Launcher PID no longer belongs to this training')
                os.kill(launcher, signal.SIGTERM)
        finally:
            for pid in stopped:
                try:
                    os.kill(pid, signal.SIGCONT)
                except ProcessLookupError:
                    pass
        end = time.monotonic() + 90
        while time.monotonic() < end:
            current = read(lifecycle_path)
            if (not any((Path('/proc') / str(pid)).exists() for pid in workers.values())
                    and not (Path('/proc') / str(current['child_pid'])).exists()
                    and current.get('exit_code') is not None):
                break
            time.sleep(.2)
        current = read(lifecycle_path)
        all_stopped = (not any((Path('/proc') / str(pid)).exists() for pid in workers.values())
                       and not (Path('/proc') / str(current['child_pid'])).exists())
        final = last_metric(folder / 'metrics.jsonl')
        receipt = {'status': 'stopped_at_complete_checkpoint' if all_stopped else 'stop_pending',
            'run_name': training['run_name'], 'requested_epochs': 2, 'selected_model_step': target,
            'selected_model_epoch': 2., 'actual_last_logged_step': final['step'],
            'unretained_extra_updates': max(0, final['step'] - target), 'checkpoint': verified,
            'all_training_processes_stopped': all_stopped, 'worker_pids': workers,
            'raw_training_lifecycle_status': current['status'],
            'raw_training_exit_code': current.get('exit_code'),
            'original_schedule_epochs': 3, 'intentional_user_stop': True,
            'training_optimizer_state_saved_at_this_checkpoint': False, 'finished_at': time.time()}
        write(receipt_path, receipt)
        write(state_path, receipt)
        print(json.dumps(receipt), flush=True)
        if not all_stopped:
            raise RuntimeError('Some owned training processes have not exited')
        return
    raise TimeoutError('Two-epoch stop controller reached its observation boundary')


if __name__ == '__main__':
    main()
