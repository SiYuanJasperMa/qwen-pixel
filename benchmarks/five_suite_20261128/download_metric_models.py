"""Download pinned small metric models to cloud storage and verify every file."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import requests
from concurrent.futures import ThreadPoolExecutor

sys.dont_write_bytecode = True
BASE = Path(__file__).resolve().parent
ROOT = BASE / 'training_assets/metric_models'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def valid(path, item):
    if not path.is_file() or path.stat().st_size != item['size']:
        return False
    if item.get('lfs'):
        return digest(path) == item['lfs']['sha256']
    content = path.read_bytes()
    return hashlib.sha1(b'blob ' + str(len(content)).encode() + b'\0' + content).hexdigest() == item['blobId']


def main():
    receipts = []
    def one(source):
        metadata = json.loads(source.read_text())
        folder = ROOT / (metadata['repo'].replace('/', '--') + '@' + metadata['revision'])
        folder.mkdir(exist_ok=True)
        files = []
        for item in metadata['files']:
            path = folder / item['rfilename']
            if path.exists() and not valid(path, item):
                raise ValueError('Existing metric asset has wrong checksum: ' + path.name)
            if not path.exists():
                part = path.with_suffix(path.suffix + '.part')
                offset = part.stat().st_size if part.exists() else 0
                if offset != item['size']:
                    route = 'resolve' if item.get('lfs') else 'raw'
                    url = ('https://hf-mirror.com/' + metadata['repo'] + '/' + route + '/' +
                           metadata['revision'] + '/' + item['rfilename'] + '?download=true&cache=' + str(time.time_ns()))
                    headers = {'Range': f'bytes={offset}-'} if offset else {}
                    client = requests.Session(); client.trust_env = False
                    with client.get(url, headers=headers, stream=True, timeout=(20, 60)) as response:
                        response.raise_for_status()
                        append = offset > 0 and response.status_code == 206
                        if append and not response.headers.get('Content-Range', '').startswith(f'bytes {offset}-'):
                            raise ValueError('Unexpected resumed model byte range')
                        with part.open('ab' if append else 'wb') as stream:
                            for block in response.iter_content(1024**2):
                                if block: stream.write(block)
                            stream.flush(); os.fsync(stream.fileno())
                if not valid(part, item):
                    raise ValueError('Downloaded metric asset checksum mismatch: ' + path.name)
                os.replace(part, path)
            files.append({'file': item['rfilename'], 'bytes': path.stat().st_size, 'sha256': digest(path)})
            print(json.dumps({'asset_verified': metadata['repo'] + '/' + item['rfilename'], 'bytes': path.stat().st_size}), flush=True)
        return {'repo': metadata['repo'], 'revision': metadata['revision'], 'folder': str(folder.resolve()),
                'files': files, 'verified_bytes': sum(f['bytes'] for f in files), 'model_loaded': False}
    with ThreadPoolExecutor(max_workers=2) as pool:
        receipts = list(pool.map(one, sorted(ROOT.glob('*_source.json'))))
    value = {'status': 'assets_verified_not_loaded', 'updated': time.time(), 'models': receipts,
             'total_bytes': sum(r['verified_bytes'] for r in receipts)}
    path = ROOT / 'verified_manifest.json'; temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n'); os.replace(temp, path)
    print(json.dumps(value), flush=True)


if __name__ == '__main__':
    main()
