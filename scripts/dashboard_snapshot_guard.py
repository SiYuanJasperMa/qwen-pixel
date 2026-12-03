"""Prevent a slow dashboard build from publishing an obsolete training snapshot."""
import fcntl
import json
import os
from pathlib import Path


class StaleTrainingSnapshot(RuntimeError):
    pass


def verify_training_snapshot(base, folder):
    base = Path(base).resolve()
    pointer = json.loads((base / 'runs/current_next_training_snapshot.json').read_text())
    paths = [(base / pointer[key]).resolve() for key in ['manifest_path', 'readback_path']]
    if not all(path.is_relative_to(base) for path in paths):
        raise StaleTrainingSnapshot('Snapshot pointer leaves the experiment directory')
    manifest, receipt = [json.loads(path.read_text()) for path in paths]
    sha = pointer['train_sha256']
    if (receipt.get('status') != 'passed'
            or manifest.get('train_sha256') != sha or receipt.get('train_sha256') != sha
            or not manifest.get('final_frozen') or not manifest.get('all_tests_protected')):
        raise StaleTrainingSnapshot('Current snapshot lacks a matching final audit receipt')
    state = json.loads((Path(folder) / 'progress.json').read_text())
    rendered = state.get('experiments', {}).get('core', {}).get('next_training_data', {})
    if (rendered.get('train_sha256') != sha
            or rendered.get('training_rows') != manifest['training_rows']
            or state.get('next_frozen_training_rows') != manifest['training_rows']
            or state.get('production', {}).get('final_qualified') != manifest['fresh_qualified_rows']):
        raise StaleTrainingSnapshot('Training snapshot advanced during dashboard collection; rebuild before upload')
    return {'train_sha256': sha, 'training_rows': manifest['training_rows'],
            'fresh_qualified_rows': manifest['fresh_qualified_rows']}


def acquire_publisher_lock(base, lock_directory=None):
    directory = Path(lock_directory) if lock_directory is not None else Path(base) / 'runtime'
    path = directory / 'dashboard_publisher.lock'
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open('a+')
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        raise RuntimeError('Another dashboard publisher holds the cloud lock')
    handle.seek(0)
    handle.truncate()
    handle.write(json.dumps({'pid': os.getpid()}) + '\n')
    handle.flush()
    return handle
