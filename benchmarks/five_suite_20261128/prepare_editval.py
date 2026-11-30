"""Freeze development cases from official dev/validation, without test tuning."""
from __future__ import annotations
import collections
import hashlib
import io
import json
import os
from pathlib import Path
import time
from concurrent.futures import ThreadPoolExecutor
import requests
import pyarrow.parquet as pq
from PIL import Image, ImageOps

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
OUT = BASE / 'inputs/editval200_v1'
PROXY = {'https': 'http://sys-proxy-rd-relay.byted.org:8118'}
SEED = 'editval200-v1-20261130'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(b)
    return h.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(value)
    os.replace(temp, path)


def download(item, repo, revision):
    path = BASE / 'raw_benchmarks/editval_validation' / item['rfilename']
    size, sha = item['lfs']['size'], item['lfs']['sha256']
    if path.exists() and path.stat().st_size == size and digest(path) == sha:
        return path
    part = path.with_suffix('.part')
    part.parent.mkdir(parents=True, exist_ok=True)
    session = requests.Session(); session.trust_env = False
    url = f'https://hf-mirror.com/datasets/{repo}/resolve/{revision}/{item["rfilename"]}'
    failures = 0
    while True:
        try:
            offset = part.stat().st_size if part.exists() else 0
            if offset == size:
                if digest(part) != sha: raise ValueError('Official validation checksum mismatch')
                os.replace(part, path)
                print(json.dumps({'download_verified': item['rfilename'], 'bytes': size}), flush=True)
                return path
            end = min(size - 1, offset + 8 * 1024**2 - 1)
            with session.get(url, params={'download': 'true'}, headers={'Range': f'bytes={offset}-{end}'},
                             proxies=PROXY, stream=True, timeout=(20, 60)) as response:
                response.raise_for_status()
                if response.status_code == 206:
                    if not response.headers.get('Content-Range', '').startswith(f'bytes {offset}-'):
                        raise ValueError('Wrong download range')
                    mode = 'ab'
                elif response.status_code == 200:
                    mode = 'wb'
                else:
                    raise ValueError('Wrong download status')
                with part.open(mode) as f:
                    for block in response.iter_content(1024**2):
                        if block: f.write(block)
            if part.stat().st_size <= offset or part.stat().st_size > size:
                raise ValueError('Invalid validation download size')
            failures = 0
            print(json.dumps({'downloading': item['rfilename'], 'bytes': part.stat().st_size, 'target': size}), flush=True)
        except Exception:
            failures += 1
            if failures == 3: raise
            time.sleep(5 * failures)


def rank(value):
    return hashlib.sha256((SEED + '/' + value).encode()).hexdigest()


def balanced(rows, count):
    pools = collections.defaultdict(list)
    for row in rows: pools[row['edit_type']].append(row)
    for pool in pools.values(): pool.sort(key=lambda r: rank(r['id']))
    selected, groups = [], set()
    while len(selected) < count:
        changed = False
        for kind in sorted(pools):
            while pools[kind] and pools[kind][0]['source_group'] in groups: pools[kind].pop(0)
            if pools[kind] and len(selected) < count:
                row = pools[kind].pop(0); selected.append(row); groups.add(row['source_group']); changed = True
        if not changed: raise ValueError('Too few distinct source groups')
    return selected


def normalize(raw, identity):
    destination = OUT / 'images' / (identity + '.png')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(io.BytesIO(raw)) as im:
        image = ImageOps.exif_transpose(im).convert('RGB')
        # Keep original pixel geometry; internal model preprocessing is separate.
        image.save(destination, compress_level=3)
        rgb = hashlib.sha256(image.tobytes()).hexdigest()
        size = list(image.size)
    return {'image': str(destination), 'source_sha256': digest(destination),
            'source_rgb_sha256': rgb, 'source_size': size}


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--after-state')
    args = parser.parse_args()
    if args.after_state:
        for _ in range(120):
            state = json.loads(Path(args.after_state).read_text())
            if state.get('status') not in ('running', 'starting'): break
            time.sleep(5)
        else: raise TimeoutError('Previous validation preparer still running')
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'manifest.json').exists():
        manifest = json.loads((OUT / 'manifest.json').read_text())
        if digest(OUT / 'tasks.jsonl') != manifest['tasks_sha256']: raise ValueError('Frozen manifest changed')
        print(json.dumps(manifest)); return
    sources = json.loads((BASE / 'official_sources/editval_source_manifest.json').read_text())
    old = ROOT / 'data/rl_smoke_en_20261125/tasks_eval64.jsonl'
    excluded = {r['id'].rsplit('_', 1)[0] for r in map(json.loads, old.read_text().splitlines())}
    local = ROOT / 'data/magicbrush_official_dev_v1/tasks.jsonl'
    magic = []
    for row in map(json.loads, local.read_text().splitlines()):
        if row['split'] != 'dev': raise ValueError('MagicBrush is not dev')
        family = row['id'].rsplit('_', 1)[0]
        if family in excluded: continue
        source = Path(row['image']); source = source if source.is_absolute() else ROOT / source
        magic.append({'id': 'editval_' + row['id'], 'benchmark': 'MagicBrush', 'split': 'dev',
                      'source_group': 'magicbrush_session/' + family.removeprefix('magicbrush_dev_'),
                      'edit_type': 'instruction_edit', 'instruction': row['instruction'],
                      '_raw_path': str(source), 'official_repo': sources['magicbrush']['repo'],
                      'export_sha256': digest(local), 'export_provenance': 'existing official dev export; original parquet not retained'})
    selected_magic = balanced(magic, 100)
    emu = sources['emu_edit']
    with ThreadPoolExecutor(max_workers=2) as pool:
        paths = list(pool.map(lambda f: download(f, emu['repo'], emu['revision']), emu['files']))
    candidates = []
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=['instruction','task','split','idx','hash']):
            for row in batch.to_pylist():
                # The pinned official validation parquet labels its rows "dev".
                # Trust the verified shard identity, and retain the native row label.
                if row['split'] not in ('validation', 'val', 'dev'): raise ValueError('Emu row is not official validation')
                candidates.append({'id': 'editval_emu_validation_' + str(row['idx']), 'benchmark': 'Emu Edit',
                    'split': 'validation', 'source_group': 'emu_source/' + str(row['hash']), 'edit_type': row['task'],
                    'instruction': row['instruction'], 'official_repo': emu['repo'], 'official_revision': emu['revision'],
                    'official_row_split': row['split'], '_idx': row['idx']})
    selected_emu = balanced(candidates, 100)
    by_idx = {r['_idx']: r for r in selected_emu}
    if len(by_idx) != 100: raise ValueError('Duplicate Emu idx')
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=8, columns=['idx','image']):
            for row in batch.to_pylist():
                if row['idx'] in by_idx:
                    task = by_idx[row['idx']]
                    task.update(normalize(row['image']['bytes'], task['id']))
    for row in selected_magic:
        row.update(normalize(Path(row.pop('_raw_path')).read_bytes(), row['id']))
    rows = selected_magic + selected_emu
    for row in rows:
        row.pop('_idx', None)
        if 'image' not in row: raise ValueError('Missing selected image')
        row['evaluation_only'] = True
    rows.sort(key=lambda r: rank(r['id']))
    write(OUT / 'tasks.jsonl', ''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows))
    write(OUT / 'protection.json', json.dumps({'forbidden_for': ['SFT','RL','teacher_data_construction'],
          'all_official_validation_source_groups': sorted({r['source_group'] for r in magic + candidates}),
          'selected_source_rgb_sha256': sorted({r['source_rgb_sha256'] for r in rows}),
          'selected_source_sha256': sorted({r['source_sha256'] for r in rows})}, indent=2))
    manifest = {'name': 'EditVal-200', 'version': 1, 'created_at': time.time(), 'cases': len(rows),
                'benchmarks': dict(collections.Counter(r['benchmark'] for r in rows)),
                'edit_types': dict(collections.Counter(r['edit_type'] for r in rows)),
                'source_groups': len({r['source_group'] for r in rows}), 'seed': SEED,
                'tasks_sha256': digest(OUT / 'tasks.jsonl'), 'official_sources': sources,
                'old_eval64_session_groups_excluded': len(excluded),
                'input': 'source RGB + original English instruction; target and mask excluded',
                'source_normalization': 'EXIF RGB at original resolution; no thumbnail',
                'purpose': 'checkpoint selection only; final five official test suites remain unchanged'}
    write(OUT / 'manifest.json', json.dumps(manifest, indent=2))
    print(json.dumps(manifest), flush=True)


if __name__ == '__main__': main()
