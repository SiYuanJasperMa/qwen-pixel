"""Freeze unseen training tasks after protecting all official evaluation images."""
from __future__ import annotations
import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from PIL import Image, ImageOps
from pixel.data_language import english_task
from pixel.production_policy import edit_family


def rows(path):
    with Path(path).open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def image_keys(path):
    with Image.open(path) as image:
        rgb = ImageOps.exif_transpose(image).convert('RGB')
        exact = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
        small = rgb.convert('L').resize((9, 8), Image.Resampling.LANCZOS)
        pixels = list(small.getdata())
        near = 0
        for y in range(8):
            for x in range(8):
                near = (near << 1) | int(pixels[y * 9 + x] > pixels[y * 9 + x + 1])
        return exact, near


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--project', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--shards', type=int, default=4)
    p.add_argument('--limit', type=int, default=4096)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--reuse-protection', action='store_true')
    p.add_argument('--stage-assets', action='store_true')
    a = p.parse_args()
    base = a.project / 'benchmarks/five_suite_20261128'
    out = a.out.resolve()
    if not out.is_relative_to((base / 'runs').resolve()) or a.shards < 1 or a.limit < 1:
        raise ValueError('Independent output under runs and positive limits required')
    if (out / 'inputs/manifest.json').exists():
        raise ValueError('Input manifest is already frozen')
    (out / 'inputs').mkdir(parents=True, exist_ok=True)
    excluded, excluded_files = set(), []
    previous = sorted(set(base.glob('sft_production*/inputs/tasks.jsonl')) |
                      set(base.glob('sft_production*/inputs/legacy_task_ids.jsonl')))
    previous.append(base / 'sft_curve_data_v2/train.jsonl')
    for path in previous:
        excluded_files.append({'path': str(path), 'sha256': digest(path)})
        for row in rows(path):
            excluded.add(row.get('meta', {}).get('task_id') or row.get('id'))
    coverage, protected, groups = {}, set(), set()
    for suite in ['magicbrush_test', 'emu_edit_test', 'gedit_test', 'pie_bench_test', 'imgedit_singleturn']:
        folder = base / 'inputs' / suite
        manifest = json.loads((folder / 'manifest.json').read_text())
        tasks = list(rows(folder / 'tasks.jsonl'))
        complete = manifest.get('assets_complete') is True
        if suite == 'imgedit_singleturn':
            complete = len(tasks) == manifest.get('tasks') == 737 and digest(folder / 'tasks.jsonl') == manifest.get('task_sha256')
        if not complete or not tasks:
            raise ValueError('Official test coverage missing: ' + suite)
        coverage[suite] = {'tasks': len(tasks), 'manifest_sha256': digest(folder / 'manifest.json'), 'task_sha256': digest(folder / 'tasks.jsonl')}
        for task in tasks:
            protected.add(Path(task['image']))
            if task.get('reference_image'):
                protected.add(Path(task['reference_image']))
            if task.get('official_session'):
                groups.add('magicbrush/image/' + task['official_session'])
            excluded.add(task['id'])
    for path in [a.project / 'data/magicbrush_official_dev_v1/tasks.jsonl', base / 'inputs/editval200_v1/tasks.jsonl']:
        for task in rows(path):
            image = Path(task['image'])
            protected.add(image if image.is_absolute() else a.project / image)
            if task['id'].startswith('magicbrush_'):
                groups.add('magicbrush/image/' + task['id'].split('_')[2])
            excluded.add(task['id'])
    protection_path = out / 'inputs/protection.json'
    if a.reuse_protection:
        protection = json.loads(protection_path.read_text())
        if (protection['coverage'] != coverage or protection['path_count'] != len(protected)
                or protection['protected_source_groups'] != sorted(groups)
                or protection['emu_validation_rows'] != 2022
                or protection['near_duplicate_hamming_threshold'] != 4):
            raise ValueError('Stored full-test protection does not match this experiment')
        exact, near = set(protection['exact_rgb_sha256']), set(protection['dhash64'])
        validation_rows = protection['emu_validation_rows']
        print(json.dumps({'phase': 'reusing_verified_protection', 'image_paths': len(protected)}), flush=True)
    else:
        print(json.dumps({'phase': 'protecting_official_test_and_validation', 'image_paths': len(protected)}), flush=True)
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            keys = list(pool.map(image_keys, sorted(protected)))
        import pyarrow.parquet as pq
        validation_rows = 0
        parquets = sorted((base / 'raw_benchmarks/editval_validation/data').glob('*.parquet'))
        if not parquets:
            raise ValueError('Full Emu validation is unavailable')
        for path in parquets:
            for batch in pq.ParquetFile(path).iter_batches(batch_size=16, columns=['image']):
                for row in batch.to_pylist():
                    keys.append(image_keys(io.BytesIO(row['image']['bytes'])))
                    validation_rows += 1
        exact, near = {x for x, _ in keys}, {x for _, x in keys}
        protection = {'coverage': coverage, 'path_count': len(protected), 'emu_validation_rows': validation_rows,
                      'exact_rgb_sha256': sorted(exact), 'dhash64': sorted(near), 'near_duplicate_hamming_threshold': 4,
                      'protected_source_groups': sorted(groups)}
        protection_path.write_text(json.dumps(protection) + '\n')
    counts = collections.Counter()
    pool, seen = [], set()
    source = a.project / 'data/editing_growth_v1/tasks_train.jsonl'
    for task in rows(source):
        if task['id'] in seen or task['id'] in excluded:
            counts['previous_reserved_or_duplicate_id'] += 1
            continue
        seen.add(task['id'])
        if task.get('dataset') not in ['sciforma', 'maskedit_en', 'maskedit_scene', 'ultraedit', 'anyedit']:
            counts['unapproved_source'] += 1
            continue
        if task.get('split') != 'train' or task.get('original_split') != 'train' or not english_task(task):
            counts['language_or_train_provenance'] += 1
            continue
        if not task.get('origin') or not task.get('source_group_id') or task.get('reference_images') or task.get('input_image_count', 1) != 1:
            counts['provenance_or_multi_image'] += 1
            continue
        family = edit_family(task)
        if family not in ['graphic_layout', 'photometric', 'object_removal']:
            counts['deferred_content_synthesis_or_unclassified'] += 1
            continue
        if task['source_group_id'] in groups:
            counts['protected_group'] += 1
            continue
        task = {**task, 'production_family_v6': family}
        pool.append(task)
    pool.sort(key=lambda t: hashlib.sha256(t['id'].encode()).hexdigest())
    checked = {}
    def check(task):
        paths = [task['image']] + ([task['target_image']] if task.get('target_image') else [])
        try:
            for path in paths:
                if path not in checked:
                    checked[path] = image_keys(path)
                x, y = checked[path]
                if x in exact or any((y ^ n).bit_count() <= 4 for n in near):
                    return None, 'heldout_exact_or_near_image'
            return task, 'eligible'
        except (OSError, ValueError) as exc:
            return None, 'asset_error:' + type(exc).__name__
    selected = []
    with ThreadPoolExecutor(max_workers=a.workers) as executor:
        for task, reason in executor.map(check, pool):
            counts[reason] += 1
            if task is not None and len(selected) < a.limit:
                selected.append(task)
    if not selected:
        raise ValueError('No eligible untried training task remains')
    asset_map = {}
    if a.stage_assets:
        assets = out / 'inputs/assets'
        assets.mkdir(exist_ok=True)
        for task in selected:
            for field in ['image', 'target_image']:
                if not task.get(field):
                    continue
                original = task[field]
                if original not in asset_map:
                    raw_hash = digest(original)
                    staged = assets / (raw_hash + '.png')
                    if not staged.exists():
                        shutil.copyfile(original, staged)
                    if digest(staged) != raw_hash:
                        raise ValueError('Staged asset hash differs from original')
                    asset_map[original] = {'path': str(staged), 'sha256': raw_hash,
                                           'bytes': staged.stat().st_size}
                task['production_original_' + field] = original
                task[field] = asset_map[original]['path']
            task['source_image'] = task['image']
        (out / 'inputs/asset_mapping.json').write_text(json.dumps(asset_map, indent=2) + '\n')
    legacy = out / 'inputs/legacy_task_ids.jsonl'
    legacy.write_text(''.join(json.dumps({'meta': {'task_id': x}}) + '\n' for x in sorted(excluded) if x))
    shard_meta = []
    for i in range(a.shards):
        tasks = selected[i::a.shards]
        path = out / 'inputs' / ('tasks_shard_' + str(i) + '.jsonl')
        path.write_text(''.join(json.dumps(t, ensure_ascii=False) + '\n' for t in tasks))
        shard_meta.append({'index': i, 'tasks': len(tasks), 'path': str(path), 'sha256': digest(path)})
    manifest = {'created_at': time.time(), 'selected_tasks': len(selected), 'maximum_teacher_responses': 2 * len(selected),
                'sources': dict(collections.Counter(t['dataset'] for t in selected)),
                'families': dict(collections.Counter(t['production_family_v6'] for t in selected)),
                'selection_counts': dict(counts), 'excluded_id_count': len(excluded), 'excluded_files': excluded_files,
                'source_inventory': str(source), 'source_inventory_sha256': digest(source),
                'all_five_test_splits_protected': True, 'full_emu_validation_protected': validation_rows,
                'protection_sha256': digest(out / 'inputs/protection.json'),
                'assets_staged': a.stage_assets, 'unique_staged_assets': len({x['path'] for x in asset_map.values()}),
                'staged_asset_bytes': sum({x['path']: x['bytes'] for x in asset_map.values()}.values()),
                'legacy_index_sha256': digest(legacy), 'shards': shard_meta,
                'selection_basis': 'untried training IDs and task families; no benchmark model success filtering',
                'current_training_data_modified': False, 'final_candidate_audit_required': True}
    (out / 'inputs/manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: v for k, v in manifest.items() if k != 'excluded_files'}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
