"""Download a pinned inference-only model manifest into cloud storage."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
import threading
import time
import requests

sys.dont_write_bytecode = True
from download_metric_models import digest, valid


def write(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--workers', type=int, default=4)
    args = p.parse_args()
    cloud = Path('/mnt/bn/embodied-lf3/masiyuan/qwen_pixel').resolve()
    if not args.out.resolve().is_relative_to(cloud):
        raise ValueError('Model assets must stay in the authorized cloud workspace')
    source = json.loads(args.source.read_text())
    if len(source['revision']) != 40 or not source['files']:
        raise ValueError('Missing pinned model revision or manifest')
    if sum(f['size'] for f in source['files']) != source['total_bytes']:
        raise ValueError('Model byte inventory differs')
    args.out.mkdir(parents=True, exist_ok=True)
    state = {'status': 'downloading', 'model_loaded': False, 'repo': source['repo'],
             'revision': source['revision'], 'source_sha256': digest(args.source),
             'total_bytes': source['total_bytes'], 'started': time.time(), 'files': {}}
    lock = threading.Lock()

    def report(name, value):
        with lock:
            state['files'][name] = value
            state['updated'] = time.time()
            write(args.out / 'progress.json', state)

    def one(item):
        name = item['rfilename']
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Unsafe asset name')
        path = args.out / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and not valid(path, item):
            raise ValueError('Preserve mismatching existing model file: ' + name)
        if not path.exists():
            part = path.with_suffix(path.suffix + '.part')
            for attempt in range(2):
                offset = part.stat().st_size if part.exists() else 0
                if offset > item['size']:
                    raise ValueError('Partial model file exceeds its declared size')
                if offset == item['size']:
                    break
                route = 'resolve' if item.get('lfs') else 'raw'
                url = f"https://hf-mirror.com/{source['repo']}/{route}/{source['revision']}/{name}?download=true&cache={time.time_ns()}"
                session = requests.Session()
                session.trust_env = False
                try:
                    with session.get(url, headers={'Range': f'bytes={offset}-'} if offset else {},
                                     stream=True, timeout=(20, 60)) as response:
                        response.raise_for_status()
                        append = offset > 0 and response.status_code == 206
                        if append and not response.headers.get('Content-Range', '').startswith(f'bytes {offset}-'):
                            raise ValueError('Resumed model range differs')
                        received = offset if append else 0
                        last = received
                        with part.open('ab' if append else 'wb') as stream:
                            for block in response.iter_content(1024**2):
                                if block:
                                    stream.write(block)
                                    received += len(block)
                                    if received > item['size']:
                                        raise ValueError('Model response exceeds manifest byte length')
                                    if received - last >= 64 * 1024**2:
                                        report(name, {'phase': 'receiving', 'bytes': received, 'expected': item['size']})
                                        last = received
                            stream.flush()
                            os.fsync(stream.fileno())
                    break
                except (requests.Timeout, requests.ConnectionError):
                    if attempt == 1:
                        raise
                    time.sleep(2)
            if not valid(part, item):
                raise ValueError('Downloaded judge file checksum differs: ' + name)
            part.replace(path)
        row = {'file': name, 'bytes': path.stat().st_size, 'sha256': digest(path)}
        report(name, {'phase': 'verified', **row})
        print(json.dumps({'asset_verified': row}), flush=True)
        return row

    rows, errors = [], []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(one, item): item['rfilename'] for item in source['files']}
        for future in as_completed(futures):
            try:
                rows.append(future.result())
            except Exception as exc:
                errors.append({'file': futures[future], 'error_type': type(exc).__name__, 'error': str(exc)[:500]})
    if errors:
        state.update(status='failed', errors=errors, ended=time.time())
        write(args.out / 'progress.json', state)
        raise RuntimeError('Judge assets incomplete; keep partial bytes and inspect errors')
    if len(rows) != len(source['files']) or sum(r['bytes'] for r in rows) != source['total_bytes']:
        raise ValueError('Final judge asset inventory incomplete')
    result = {**state, 'status': 'assets_verified_not_loaded', 'files': sorted(rows, key=lambda r: r['file']),
              'finished': time.time()}
    write(args.out / 'verified_manifest.json', result)
    write(args.out / 'progress.json', result)
    print(json.dumps({'status': result['status'], 'total_bytes': source['total_bytes']}), flush=True)


if __name__ == '__main__':
    main()
