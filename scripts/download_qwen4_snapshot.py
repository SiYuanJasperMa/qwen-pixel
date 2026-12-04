"""Download one pinned Qwen4 snapshot entirely on the cloud volume."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import threading
import time


def write(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-id', required=True)
    parser.add_argument('--revision', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--runtime', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--enable-xet', action='store_true')
    args = parser.parse_args()
    for directory in (args.output, args.runtime):
        if not str(directory.resolve()).startswith('/mnt/bn/'):
            raise ValueError('Model and cache must stay on a cloud volume')
        directory.mkdir(parents=True, exist_ok=True)
    for name, folder in [('HF_HOME', 'hf'), ('HF_XET_CACHE', 'xet'),
                         ('TMPDIR', 'tmp')]:
        directory = args.runtime / folder
        directory.mkdir(exist_ok=True)
        os.environ[name] = str(directory)
    os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
    os.environ['HF_HUB_DISABLE_XET'] = '0' if args.enable_xet else '1'
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    from huggingface_hub import HfApi, snapshot_download
    api = HfApi(endpoint='https://hf-mirror.com')
    info = api.model_info(args.model_id, revision=args.revision,
                          files_metadata=True)
    if info.sha != args.revision:
        raise ValueError('Model revision mismatch')
    expected = {s.rfilename: s.size for s in info.siblings}
    expected_hashes = {s.rfilename: s.lfs.sha256 for s in info.siblings if s.lfs}
    state = {'model_id': args.model_id, 'revision': info.sha,
             'stage': 'downloading', 'started_at': time.time(),
             'transport': 'native_xet' if args.enable_xet else 'http',
             'expected_bytes': sum(n for n in expected.values() if n is not None)}
    stop = threading.Event()

    def progress():
        while not stop.is_set():
            files = [p for p in args.output.glob('model-*.safetensors') if p.is_file()]
            partial = list((args.output / '.cache/huggingface/download').glob('*.incomplete'))
            state.update(updated_at=time.time(), completed_weight_shards=len(files),
                         visible_weight_bytes=sum(p.stat().st_size for p in files),
                         partial_bytes=sum(p.stat().st_size for p in partial if p.exists()))
            write(args.runtime / 'download_state.json', state)
            stop.wait(10)

    worker = threading.Thread(target=progress, daemon=True)
    worker.start()
    try:
        snapshot_download(repo_id=args.model_id, revision=args.revision,
                          local_dir=str(args.output), cache_dir=str(args.runtime / 'hf'),
                          max_workers=args.workers)
        state['stage'] = 'verifying'
        hashes = {}
        for name, expected_size in expected.items():
            path = args.output / name
            if not path.is_file() or (expected_size is not None and path.stat().st_size != expected_size):
                raise ValueError('Missing or incomplete model file: ' + name)
            if name.endswith('.safetensors'):
                digest = hashlib.sha256()
                with path.open('rb') as stream:
                    for block in iter(lambda: stream.read(8 * 1024 ** 2), b''):
                        digest.update(block)
                hashes[name] = digest.hexdigest()
                if name in expected_hashes and hashes[name] != expected_hashes[name]:
                    raise ValueError('Model file SHA-256 mismatch: ' + name)
        index = json.loads((args.output / 'model.safetensors.index.json').read_text())
        referenced = set(index['weight_map'].values())
        if not referenced.issubset(hashes):
            raise ValueError('Model index references unverified shards')
        receipt = {'model_id': args.model_id, 'revision': info.sha,
                   'files_verified': len(expected), 'weight_shards': len(hashes),
                   'weight_files_sha256': hashes,
                   'weight_tensor_bytes': index['metadata']['total_size'],
                   'completed_at': time.time()}
        write(args.output / 'model_snapshot_complete.json', receipt)
        state.update(stage='complete', completed_at=receipt['completed_at'])
        print(json.dumps(receipt), flush=True)
    except Exception as exc:
        state.update(stage='failed', error_type=type(exc).__name__,
                     error=str(exc)[:1000], ended_at=time.time())
        raise
    finally:
        stop.set()
        worker.join()
        write(args.runtime / 'download_state.json', state)


if __name__ == '__main__':
    main()
