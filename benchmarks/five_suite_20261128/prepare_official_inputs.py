"""Prepare verified official evaluation shards incrementally; never use train data."""
from __future__ import annotations
import argparse
import collections
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from PIL import Image, ImageOps
import pyarrow as pa
import pyarrow.parquet as pq

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parents[1]))
from pixel.data_language import english_task


def atomic(path, text):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(text)
    os.replace(temp, path)


def image(value, root, key):
    if isinstance(value, dict):
        raw = value.get('bytes')
        if raw is None:
            raise ValueError('Official image bytes missing; do not resolve an unknown path')
    elif isinstance(value, bytes):
        raw = value
    else:
        raise ValueError('Unsupported official image feature')
    destination = root / 'images' / (key + '.png')
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        try:
            with Image.open(destination) as cached:
                cached.verify()
        except (OSError, ValueError):
            destination.unlink()
    if not destination.exists():
        with Image.open(io.BytesIO(raw)) as im:
            rgb = ImageOps.exif_transpose(im).convert('RGB')
            rgb.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
            temporary = destination.with_suffix('.tmp')
            rgb.save(temporary, format='PNG', compress_level=1)
            os.replace(temporary, destination)
    digest = hashlib.sha256(destination.read_bytes()).hexdigest()
    return str(destination), digest


def prepare(selected=None):
    raw = BASE / 'raw_benchmarks'
    official = json.loads((raw / 'manifest.json').read_text())
    status = json.loads((raw / 'status.json').read_text())
    report = {}
    for suite, name, expected in [('magicbrush', 'MagicBrush', 1053), ('emu_edit', 'Emu Edit', 3589), ('gedit', 'GEdit-Bench', None)]:
        if selected and suite not in selected:
            continue
        root = BASE / 'inputs' / (suite + '_test')
        root.mkdir(exist_ok=True)
        wanted = [x for x in official['files'] if x['suite'] == suite and x['filename'].endswith(('.parquet', '.arrow'))]
        files = [x for x in wanted if status.get('files', {}).get(suite + '/' + x['filename'], {}).get('status') in ('verified', 'verified_existing')]
        fingerprint = hashlib.sha256(json.dumps([x['filename'] for x in files]).encode()).hexdigest()
        manifest_path = root / 'manifest.json'
        if manifest_path.exists() and json.loads(manifest_path.read_text()).get('verified_shards_fingerprint') == fingerprint:
            report[suite] = json.loads(manifest_path.read_text())
            continue
        tasks = {}
        for item in files:
            path = Path(item['path'])
            if path.suffix == '.parquet':
                columns = ['img_id', 'turn_index', 'source_img', 'instruction', 'target_img'] if suite == 'magicbrush' else ['instruction', 'image', 'task', 'split', 'idx', 'hash']
                batches = pq.ParquetFile(path).iter_batches(batch_size=16, columns=columns)
            else:
                batches = pa.ipc.open_stream(pa.memory_map(str(path), 'r'))
            def convert(row):
                    if suite == 'magicbrush':
                        identity = f'magicbrush_test_{row["img_id"]}_{row["turn_index"]}'
                        instruction, source = row['instruction'], row['source_img']
                        family, kind = 'magicbrush_session/' + str(row['img_id']), 'instruction_edit'
                    elif suite == 'emu_edit':
                        if row['split'] != 'test':
                            raise ValueError('Emu Edit row is outside official test split')
                        identity = 'emu_test_' + str(row['idx'])
                        instruction, source = row['instruction'], row['image']
                        family, kind = 'emu_source/' + row['hash'], row['task']
                    else:
                        if row['instruction_language'] != 'en':
                            return None
                        identity = 'gedit_en_' + row['task_type'] + '_' + row['key']
                        instruction, source = row['instruction'], row['input_image']
                        family, kind = 'gedit_source/' + row['key'], row['task_type']
                    # GEdit's official language tag defines the English split.
                    # An English editing instruction can quote text in another language.
                    if suite != 'gedit' and not english_task({'instruction': instruction}):
                        raise ValueError('Non-English row in the selected evaluation range')
                    src, sha = image(source, root, identity + '_source')
                    task = {'id': identity, 'benchmark': name, 'split': 'test',
                            'instruction': instruction, 'image': src, 'source_sha256': sha,
                            'source_group': family, 'edit_type': kind,
                            'official_repo': item['repo'], 'official_revision': item['revision']}
                    if suite == 'gedit':
                        task.update(instruction_language=row['instruction_language'],
                                    language_selection='official language tag; original text preserved',
                                    heuristic_english_only=english_task({'instruction': instruction}))
                    if suite == 'magicbrush':
                        target, target_hash = image(row['target_img'], root, identity + '_target')
                        task.update(reference_image=target, reference_sha256=target_hash,
                                    official_session=str(row['img_id']), turn_index=row['turn_index'])
                    return identity, task
            with ThreadPoolExecutor(max_workers=8) as pool:
                for batch in batches:
                    if suite == 'gedit':
                        batch = batch.select(['task_type', 'key', 'instruction', 'instruction_language', 'input_image'])
                    for converted in pool.map(convert, batch.to_pylist()):
                        if converted is None:
                            continue
                        identity, task = converted
                        if identity in tasks:
                            if tasks[identity] == task:
                                continue
                            raise ValueError('Conflicting official evaluation case ID: ' + identity)
                        tasks[identity] = task
            print(json.dumps({'prepared_shard': item['filename'], 'suite': suite, 'cases_so_far': len(tasks)}), flush=True)
        complete = bool(wanted) and len(files) == len(wanted)
        if complete and expected is not None and len(tasks) != expected:
            raise ValueError(f'{name} expected {expected} cases, found {len(tasks)}')
        ordered = sorted(tasks.values(), key=lambda t: t['id'])
        atomic(root / 'tasks.jsonl', ''.join(json.dumps(t, ensure_ascii=False) + '\n' for t in ordered))
        manifest = {'suite': name, 'prepared_cases': len(tasks), 'scheduled_full_cases': expected if expected is not None else len(tasks) if complete else None,
                    'verified_shards': len(files), 'expected_shards': len(wanted),
                    'assets_complete': complete, 'verified_shards_fingerprint': fingerprint,
                    'input': 'official source + original English instruction; target/mask excluded',
                    'source_normalization': 'EXIF-transposed RGB; no upscaling; max side 1024',
                    'source_groups': len({t['source_group'] for t in ordered}), 'updated': time.time()}
        atomic(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
        report[suite] = manifest
        print(json.dumps(manifest, ensure_ascii=False), flush=True)
    atomic(BASE / 'inputs/official_preparation_status.json', json.dumps(report, ensure_ascii=False, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--watch', action='store_true')
    parser.add_argument('--suite', action='append', choices=['magicbrush', 'emu_edit', 'gedit'])
    args = parser.parse_args()
    while True:
        try:
            prepare(args.suite)
        except Exception as exc:
            print(json.dumps({'preparation_error': type(exc).__name__, 'message': str(exc)[:300]}), flush=True)
            if not args.watch:
                raise
        if not args.watch:
            break
        time.sleep(60)


if __name__ == '__main__':
    main()
