"""Publish the image-editing dashboard with a cloud singleton and snapshot guard."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

from dashboard_snapshot_guard import acquire_publisher_lock, verify_training_snapshot
import dashboard_snapshot_guard as snapshot_guard
import build_training_dashboard as renderer
from build_training_dashboard import BASE

ROOT = Path(os.environ.get('QWEN_PIXEL_PROJECT', Path(__file__).resolve().parents[1]))
RUNTIME = Path(os.environ.get('QWEN_PIXEL_DASHBOARD_RUNTIME', ROOT / 'benchmarks/five_suite_20261128/runtime'))
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['HF_HOME'] = str(RUNTIME / 'dashboard_hf')
os.environ['HF_XET_CACHE'] = str(RUNTIME / 'dashboard_hf/xet')
os.environ['HF_HUB_DISABLE_XET'] = '1'
os.environ['TMPDIR'] = str(RUNTIME / 'tmp')
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / 'scripts'))
from publish_magicbrush_teacher_progress import token
from huggingface_hub import HfApi


def load_renderer(path=None):
    # importlib.reload resolves again through sys.path. The project fallback
    # scripts can otherwise replace a pinned release after the first build.
    path = Path(path) if path is not None else Path(__file__).with_name('build_training_dashboard.py')
    spec = importlib.util.spec_from_file_location('qwen_current_dashboard_renderer', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--once', action='store_true')
    parser.add_argument('--interval', type=int, default=300)
    parser.add_argument('--token-file', type=Path)
    parser.add_argument('--use-formal-cache', action='store_true',
                        help='Reuse dated formal benchmark cache while refreshing training and RL evidence')
    args = parser.parse_args()
    # Retain the open descriptor for the entire process lifetime.
    (RUNTIME / 'tmp').mkdir(parents=True, exist_ok=True)
    publisher_lock = acquire_publisher_lock(BASE, RUNTIME)
    if args.token_file:
        if args.token_file.stat().st_mode & 0o077:
            raise ValueError('Dashboard token file must have owner-only permissions')
        credential = args.token_file.read_text().strip()
    else:
        credential = token()
    api = HfApi(endpoint='https://hf-mirror.com', token=credential)
    while True:
        try:
            active_renderer = load_renderer()
            folder, assets = active_renderer.build(refresh_formal=not args.use_formal_cache)
            current = verify_training_snapshot(BASE, folder)
            commit = api.upload_folder(repo_id='HuggingFriends/qwen-pixel-live', repo_type='space',
                                       folder_path=str(folder),
                                       allow_patterns=['index.html', 'README.md', 'progress.json', 'history.json', *sorted(assets)],
                                       commit_message='Publish verified image editing dashboard')
            receipt = {'updated_utc': time.time(), 'status': 'published',
                       'url': 'https://huggingfriends-qwen-pixel-live.static.hf.space/index.html',
                       'commit_url': str(commit.commit_url), 'commit_oid': str(commit.oid),
                       'interval_seconds': args.interval, 'training_snapshot': current,
                       'publisher_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                       'renderer_sha256': hashlib.sha256(Path(active_renderer.__file__).read_bytes()).hexdigest(),
                       'collector_sha256': hashlib.sha256(Path(active_renderer.experiments.__file__).read_bytes()).hexdigest(),
                       'template_sha256': hashlib.sha256(Path(active_renderer.__file__).with_name('training_dashboard.html').read_bytes()).hexdigest(),
                       'snapshot_guard_sha256': hashlib.sha256(Path(snapshot_guard.__file__).read_bytes()).hexdigest()}
            publication = Path(os.environ.get('QWEN_PIXEL_DASHBOARD_RECEIPT', BASE / 'dashboard_publication.json'))
            publication.write_text(json.dumps(receipt, indent=2) + '\n')
            print(json.dumps(receipt), flush=True)
        except Exception as exc:
            print(json.dumps({'status': 'publish_error', 'type': type(exc).__name__,
                              'message': str(exc)[:300]}), flush=True)
            if args.once:
                raise
        if args.once:
            break
        time.sleep(args.interval)
    publisher_lock.close()


if __name__ == '__main__':
    main()
