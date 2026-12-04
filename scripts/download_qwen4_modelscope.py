"""Reuse HF shards and fill a pinned, verified snapshot from ModelScope."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import shutil
import threading
import time


def write(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def digest(path, algorithm='sha256', git_blob=False):
    h = hashlib.new(algorithm)
    if git_blob:
        h.update(b'blob ' + str(path.stat().st_size).encode() + b'\0')
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 ** 2), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--hf-manifest', type=Path, required=True)
    p.add_argument('--ms-manifest', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--runtime', type=Path, required=True)
    p.add_argument('--first-shard-tail', type=Path)
    p.add_argument('--workers', type=int, default=8)
    args = p.parse_args()
    hf = json.loads(args.hf_manifest.read_text())
    ms = json.loads(args.ms_manifest.read_text())
    model_id = 'Qwen/Qwen4-35B-A3B'
    revision = '849378c8db0d4537b7c6731738147378729d8920'
    assert hf['sha'] == revision and ms['Success'] is True
    ms_files = {x['Path']: x for x in ms['Data']['Files'] if x['Type'] == 'blob'}
    files = hf['siblings']
    weights = [x for x in files if x['rfilename'].endswith('.safetensors')]
    assert len(weights) == 33
    for item in weights:
        other = ms_files[item['rfilename']]
        assert other['Size'] == item['size'] and other['Sha256'] == item['lfs']['sha256']
    for directory in [args.output, args.runtime]:
        if not str(directory.resolve()).startswith('/mnt/bn/'):
            raise ValueError('All model and cache files must remain on cloud storage')
        directory.mkdir(parents=True, exist_ok=True)
    os.environ.update(MODELSCOPE_CACHE=str(args.runtime / 'cache'),
                      TMPDIR=str(args.runtime / 'tmp'), PYTHONDONTWRITEBYTECODE='1')
    (args.runtime / 'tmp').mkdir(exist_ok=True)
    from modelscope.hub.file_download import model_file_download
    import requests
    state = {'model_id': model_id, 'revision': revision, 'transport': 'modelscope',
             'stage': 'downloading', 'started_at': time.time(),
             'expected_bytes': sum(x['size'] for x in files), 'verified_files': 0,
             'verified_weight_shards': 0, 'reused_files': 0, 'completed_weight_shards': 0}
    lock = threading.Lock()
    receipts = {}
    stopped = threading.Event()

    def snapshot():
        while not stopped.is_set():
            with lock:
                current = list(args.output.glob('model-*.safetensors'))
                state.update(updated_at=time.time(), completed_weight_shards=len(current),
                             visible_weight_bytes=sum(x.stat().st_size for x in current))
                write(args.runtime / 'download_state.json', state)
            stopped.wait(10)

    def valid(path, item):
        if not path.is_file() or path.stat().st_size != item['size']:
            return False
        return (digest(path) == item['lfs']['sha256'] if item.get('lfs') else
                digest(path, 'sha1', True) == item['blobId'])

    def pinned(name):
        # Small files differ between mirrors. Keep the snapshot equal to the
        # pinned HF revision; the mirror serves it when huggingface.co is
        # unreachable, and answers 429 while its shared quota is exhausted.
        relative = model_id + '/resolve/' + revision + '/' + name
        for attempt in range(8):
            for base in ['https://hf-mirror.com/', 'https://huggingface.co/']:
                try:
                    response = requests.get(base + relative, timeout=60)
                except requests.ConnectionError:
                    continue
                if response.status_code == 200:
                    return response.content
            time.sleep(min(5 * 2 ** attempt, 60))
        raise RuntimeError('Pinned small model file is unavailable: ' + name)

    def fetch(item):
        name = item['rfilename']
        path = args.output / name
        reused = path.is_file() and valid(path, item)
        source = 'reused_hf' if reused else 'modelscope'
        if not reused:
            if path.exists() and name.endswith('.safetensors'):
                raise ValueError('Existing model weight differs from pinned HF content: ' + name)
            if not path.exists():
                # Finish the first HTTP shard using the already verified range probe.
                assembled = False
                if name == 'model-00001-of-00033.safetensors' and args.first_shard_tail:
                    tail = args.first_shard_tail
                    candidates = list((args.output / '.cache/huggingface/download').glob(
                        '*.' + item['lfs']['sha256'] + '.*.incomplete'))
                    candidate = next((x for x in candidates if x.stat().st_size == 3827302400), None)
                    if candidate and tail.stat().st_size == item['size'] - 3827302400:
                        staging = args.runtime / 'assembled_first_shard.safetensors'
                        shutil.copyfile(candidate, staging)
                        with staging.open('ab') as out, tail.open('rb') as source_stream:
                            shutil.copyfileobj(source_stream, out)
                        if valid(staging, item):
                            staging.replace(path)
                            assembled = True
                if not assembled:
                    other = ms_files[name]
                    model_file_download(model_id, name, revision=other['Revision'],
                        local_dir=str(args.output), cache_dir=str(args.runtime / 'cache'),
                        endpoint='https://www.modelscope.ai')
            if not valid(path, item):
                if name.endswith('.safetensors'):
                    raise ValueError('ModelScope weight checksum mismatch: ' + name)
                # Preserve the mirror copy, then restore the exact pinned file.
                archive = args.runtime / 'modelscope_originals' / name
                archive.parent.mkdir(parents=True, exist_ok=True)
                if not archive.exists():
                    shutil.copy2(path, archive)
                path.write_bytes(pinned(name))
                source = 'hf_mirror'
                if not valid(path, item):
                    raise ValueError('Pinned small model file checksum mismatch: ' + name)
        record = {'name': name, 'bytes': path.stat().st_size,
                  'sha256': item['lfs']['sha256'] if item.get('lfs') else digest(path),
                  'source': source,
                  'modelscope_file_revision': ms_files[name]['Revision']}
        with lock:
            receipts[name] = record
            state['verified_files'] += 1
            state['reused_files'] += int(reused)
            state['verified_weight_shards'] += int(name.endswith('.safetensors'))
        print(json.dumps({'file_verified': name, 'source': record['source'],
                          'bytes': record['bytes']}), flush=True)

    watcher = threading.Thread(target=snapshot, daemon=True)
    watcher.start()
    try:
        # Downloads and verification run together; existing 64 GB is not fetched again.
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for future in as_completed([pool.submit(fetch, item) for item in files]):
                future.result()
        index = json.loads((args.output / 'model.safetensors.index.json').read_text())
        hashes = {name: row['sha256'] for name, row in receipts.items() if name.endswith('.safetensors')}
        assert len(hashes) == 33 and set(index['weight_map'].values()).issubset(hashes)
        result = {'model_id': model_id, 'revision': revision, 'transport': 'modelscope',
                  'files_verified': len(receipts), 'weight_shards': 33,
                  'weight_files_sha256': hashes, 'weight_tensor_bytes': index['metadata']['total_size'],
                  'modelscope_files': receipts, 'completed_at': time.time()}
        write(args.output / 'model_snapshot_complete.json', result)
        state.update(stage='complete', completed_at=result['completed_at'])
    except Exception as exc:
        state.update(stage='failed', error_type=type(exc).__name__, error=str(exc)[:1000])
        raise
    finally:
        stopped.set()
        watcher.join()
        write(args.runtime / 'download_state.json', state)


if __name__ == '__main__':
    main()
