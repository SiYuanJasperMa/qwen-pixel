"""Download only the pinned official ImgEdit Judge inference assets to the cloud."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
import threading
import time

sys.dont_write_bytecode = True

REPO = 'datasets/sysuyy/ImgEdit'
REVISION = 'f8de753484a2b6bd37f135fd20d308b66b09a523'
PREFIX = 'ImgEdit_Judge/'
NAMES = {'added_tokens.json', 'chat_template.json', 'config.json', 'generation_config.json',
         'merges.txt', 'model.safetensors.index.json', 'preprocessor_config.json',
         'special_tokens_map.json', 'tokenizer.json', 'tokenizer_config.json', 'vocab.json',
         *[f'model-{i:05d}-of-00004.safetensors' for i in range(1, 5)]}
WEIGHTS = {'model-00001-of-00004.safetensors': '6b9027431c397aeefb3cd3d4563f83b64754bd7c14a8239d1f37726fac33001c',
           'model-00002-of-00004.safetensors': '9b51baa8fe739bfe04918315214993e419fe2adb12c71ac5cf0cff0a104e0ca5',
           'model-00003-of-00004.safetensors': 'eaee3ca789ae2e20792793fce8367b037085b3abaf64881f4598f270a5c5114b',
           'model-00004-of-00004.safetensors': '3353c0c85b79935cce4a66685565ec44ed6a40c0e1fcbb2397b7fb1e3b0a8d9f'}


def write(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    import requests
    from download_metric_models import valid, digest
    root = args.project / 'benchmarks/five_suite_20261128/training_assets/imgedit_judge'
    root.mkdir(parents=True, exist_ok=True)
    source_path = root / 'source.json'
    if source_path.exists():
        source = json.loads(source_path.read_text())
        if source['repo'] != REPO or source['revision'] != REVISION:
            raise ValueError('Existing asset namespace has another dataset revision')
    else:
        client = requests.Session(); client.trust_env = False
        response = client.get('https://hf-mirror.com/api/' + REPO + '/tree/' + REVISION + '/ImgEdit_Judge', timeout=(20, 60))
        response.raise_for_status()
        selected = [r for r in response.json() if r['path'].removeprefix(PREFIX) in NAMES]
        if len(selected) != len(NAMES):
            raise ValueError('Incomplete official inference asset list')
        files = []
        for item in selected:
            row = {'rfilename': item['path'], 'size': item['size'], 'blobId': item['oid']}
            if item.get('lfs'):
                row['lfs'] = {'sha256': item['lfs']['oid']}
            name = Path(item['path']).name
            if name in WEIGHTS and row.get('lfs', {}).get('sha256') != WEIGHTS[name]:
                raise ValueError('Official model shard identity differs')
            files.append(row)
        source = {'repo': REPO, 'revision': REVISION, 'files': files,
                  'total_bytes': sum(r['size'] for r in files),
                  'scope': 'official judge weights, tokenizer, processor and generation config only'}
        write(source_path, source)
    progress = {'status': 'downloading', 'model_loaded': False, 'repo': REPO, 'revision': REVISION,
                'total_bytes': source['total_bytes'], 'files': {}, 'started': time.time()}
    lock = threading.Lock()

    def report(name, value):
        with lock:
            progress['files'][name] = value
            progress['updated'] = time.time()
            write(root / 'progress.json', progress)

    def one(item):
        name = item['rfilename']; path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and not valid(path, item):
            raise ValueError('Existing official judge asset has a different checksum: ' + name)
        if not path.exists():
            part = path.with_suffix(path.suffix + '.part')
            for attempt in range(2):
                offset = part.stat().st_size if part.exists() else 0
                if offset > item['size']:
                    raise ValueError('Partial asset is larger than its expected size')
                if offset == item['size']:
                    break
                route = 'resolve' if item.get('lfs') else 'raw'
                url = f'https://hf-mirror.com/{REPO}/{route}/{REVISION}/{name}?download=true&cache={time.time_ns()}'
                client = requests.Session(); client.trust_env = False
                try:
                    with client.get(url, headers={'Range': f'bytes={offset}-'} if offset else {},
                                    stream=True, timeout=(20, 60)) as response:
                        response.raise_for_status()
                        append = offset > 0 and response.status_code == 206
                        if append and not response.headers.get('Content-Range', '').startswith(f'bytes {offset}-'):
                            raise ValueError('Unexpected resumed byte range')
                        received = offset if append else 0; reported = received
                        with part.open('ab' if append else 'wb') as stream:
                            for block in response.iter_content(1024 ** 2):
                                if block:
                                    stream.write(block); received += len(block)
                                    if received - reported >= 64 * 1024 ** 2:
                                        report(name, {'phase': 'receiving', 'bytes': received, 'expected': item['size']})
                                        reported = received
                            stream.flush(); os.fsync(stream.fileno())
                    break
                except (requests.Timeout, requests.ConnectionError):
                    if attempt == 1:
                        raise
                    time.sleep(2)
            if not valid(part, item):
                raise ValueError('Official judge download checksum mismatch: ' + name)
            part.replace(path)
        result = {'file': name, 'bytes': path.stat().st_size, 'sha256': digest(path)}
        report(name, {'phase': 'verified', **result})
        print(json.dumps({'asset_verified': result}), flush=True)
        return result

    results, errors = [], []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = {pool.submit(one, item): item['rfilename'] for item in source['files']}
        for future in as_completed(pending):
            try:
                results.append(future.result())
            except Exception as exc:
                errors.append({'file': pending[future], 'type': type(exc).__name__, 'error': str(exc)[:500]})
    if errors:
        progress.update(status='failed', errors=errors, finished=time.time())
        write(root / 'progress.json', progress)
        raise RuntimeError('Official judge assets incomplete; preserve partial files and inspect errors')
    model = root / 'ImgEdit_Judge'
    config = json.loads((model / 'config.json').read_text())
    index = json.loads((model / 'model.safetensors.index.json').read_text())
    if config['model_type'] != 'qwen2_5_vl' or set(index['weight_map'].values()) != set(WEIGHTS):
        raise ValueError('Official judge architecture or shard index differs')
    manifest = {'status': 'assets_verified_not_loaded', 'model_loaded': False, 'repo': REPO,
                'revision': REVISION, 'model_path': str(model), 'files': sorted(results, key=lambda r: r['file']),
                'total_bytes': sum(r['bytes'] for r in results), 'finished': time.time()}
    write(root / 'verified_manifest.json', manifest)
    progress.update(status='assets_verified_not_loaded', finished=time.time())
    write(root / 'progress.json', progress)
    print(json.dumps(manifest), flush=True)


if __name__ == '__main__':
    main()
