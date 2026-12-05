"""Freeze outcome-independent official-test screening cohorts."""
import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
import urllib.parse


SUITES = {
    'MagicBrush': 'magicbrush_test',
    'Emu Edit': 'emu_edit_test',
    'PIE-Bench++': 'pie_bench_pp_test',
    'GEdit-Bench': 'gedit_test',
    'ImgEdit-Bench': 'imgedit_singleturn',
}
REVISION = '6a97559ae89e150b2a85e8a453917a038859499a'
SEED = 'pixel-radar-official-screen-20261205-v1'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def select(rows, count, suite):
    """Equal official-type coverage; ties and case ordering use a fixed hash."""
    groups = collections.defaultdict(list)
    for row in rows:
        groups[row['edit_type']].append(row)
    types = sorted(groups)
    quotas = {key: min(len(groups[key]), count // len(types) + (i < count % len(types)))
              for i, key in enumerate(types)}
    while sum(quotas.values()) < count:
        changed = False
        for key in types:
            if quotas[key] < len(groups[key]) and sum(quotas.values()) < count:
                quotas[key] += 1
                changed = True
        if not changed:
            raise ValueError('Official pool has fewer cases than requested')
    selected = []
    for key in types:
        if len(groups[key]) < quotas[key]:
            raise ValueError('Insufficient official cases in ' + suite + '/' + key)
        order = sorted(groups[key], key=lambda row: hashlib.sha256(
            (SEED + '/' + suite + '/' + row['id']).encode()).hexdigest())
        selected.extend(order[:quotas[key]])
    return selected, quotas


def download_chart(row, root, token_file):
    import requests
    from PIL import Image, ImageOps
    case_id = 'chartsync_' + row['image_id']
    outputs = {}
    for kind, key in [('source', 'original_image_path'), ('target', 'edited_image_path')]:
        relative = row[key].removeprefix('ChartSync/')
        if relative.startswith('/') or '..' in Path(relative).parts:
            raise ValueError('Invalid official asset path')
        native = root / 'inputs/chartsync_origin' / relative
        native.parent.mkdir(parents=True, exist_ok=True)
        if not native.is_file():
            headers = {'Cache-Control': 'no-cache', 'User-Agent': 'qwen-pixel-benchmark'}
            if token_file:
                headers['Authorization'] = 'Bearer ' + Path(token_file).read_text().strip()
            url = 'https://hf-mirror.com/datasets/JiakangYu/ChartSync/resolve/' + REVISION + '/' + urllib.parse.quote(relative)
            response = requests.get(url, params={'download': 'true', 'v': time.time_ns()},
                                    headers=headers, timeout=(15, 60))
            response.raise_for_status()
            temporary = native.with_suffix('.download.tmp')
            temporary.write_bytes(response.content)
            with Image.open(temporary) as image:
                image.verify()
            temporary.replace(native)
        destination = (root / 'inputs/chartsync_source' if kind == 'source'
                       else root / 'private_references/chartsync') / (case_id + '.png')
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.is_file():
            with Image.open(native) as image:
                rgb = ImageOps.exif_transpose(image).convert('RGB')
                rgb.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
                rgb.save(destination)
        outputs[kind] = destination
        outputs[kind + '_official_sha256'] = sha(native)
    return {
        'id': case_id, 'benchmark': 'ChartSync', 'split': 'official_evaluation',
        'instruction': row['instruction'], 'image': str(outputs['source']),
        'source_sha256': sha(outputs['source']), 'source_group': 'chartsync/' + row['image_id'],
        'edit_type': row['edit_category'], 'object_category': row['object_category'],
        'official_repo': 'JiakangYu/ChartSync', 'official_revision': REVISION,
        'reference_image': str(outputs['target']), 'reference_sha256': sha(outputs['target']),
        'official_source_sha256': outputs['source_official_sha256'],
        'official_target_sha256': outputs['target_official_sha256'], 'evaluation_only': True,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--per-suite', type=int, default=100)
    parser.add_argument('--hf-token-file', type=Path)
    parser.add_argument('--download-workers', type=int, default=8)
    parser.add_argument('--include-chartsync', action='store_true')
    args = parser.parse_args()
    if not args.root.resolve().is_relative_to(args.project / 'benchmarks/five_suite_20261128/runs'):
        raise ValueError('Experiment outputs must use the authorised cloud directory')
    args.root.mkdir(parents=True, exist_ok=True)
    if (args.root / 'inputs/manifest.json').exists():
        raise ValueError('Frozen cohort already exists; do not select it again')
    tasks, references, sources = [], [], {}
    for suite, folder in SUITES.items():
        path = args.project / 'benchmarks/five_suite_20261128/inputs' / folder / 'tasks.jsonl'
        pool = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if suite == 'MagicBrush':
            pool = [row for row in pool if row.get('turn_index') == 1]
        if any(row.get('split') not in {'test', 'evaluation', None} for row in pool):
            raise ValueError('Expected official test/evaluation rows')
        selected, quotas = select(pool, args.per_suite, suite)
        sources[suite] = {'path': str(path), 'parent_tasks_sha256': sha(path),
                          'pool_cases': len(pool), 'selected_cases': len(selected),
                          'official_type_quotas': quotas,
                          'view': 'official first turn' if suite == 'MagicBrush' else 'official single-call view'}
        for row in selected:
            if sha(row['image']) != row['source_sha256']:
                raise ValueError('Official source differs from prepared input: ' + row['id'])
            references.append(dict(row, benchmark=suite))
            tasks.append({key: row[key] for key in ['id', 'instruction', 'image',
                                                    'source_sha256', 'source_group', 'edit_type']}
                         | {'benchmark': suite, 'evaluation_only': True,
                            'official_revision': row.get('official_revision')})
    if not args.include_chartsync:
        return freeze(args.root, tasks, references, sources, args.per_suite)
    chart_path = args.root / 'inputs/chartsync_origin/chartsync_benchmark.json'
    chart = json.loads(chart_path.read_text())
    if len(chart) != 870 or len({row['image_id'] for row in chart}) != 870:
        raise ValueError('Official ChartSync manifest identity/count differs')
    chart_types = {'single_text_only', 'multi_text_only',
                   'single_text_geometry_coupled', 'multi_text_geometry_coupled'}
    if {row['edit_category'] for row in chart} != chart_types:
        raise ValueError('Unexpected official ChartSync categories')
    simplified = [dict(row, id='chartsync_' + row['image_id'], edit_type=row['edit_category'])
                  for row in chart]
    selected, quotas = select(simplified, args.per_suite, 'ChartSync')
    with ThreadPoolExecutor(max_workers=args.download_workers) as pool:
        prepared = list(pool.map(lambda row: download_chart(row, args.root, args.hf_token_file), selected))
    sources['ChartSync'] = {'official_repo': 'JiakangYu/ChartSync', 'revision': REVISION,
                           'parent_tasks_sha256': sha(chart_path), 'pool_cases': 870,
                           'selected_cases': len(prepared), 'official_type_quotas': quotas,
                           'view': 'official text-only and geometry-coupled categories'}
    for row in prepared:
        references.append(row)
        tasks.append({key: row[key] for key in ['id', 'benchmark', 'instruction', 'image',
                                                'source_sha256', 'source_group', 'edit_type',
                                                'official_revision', 'evaluation_only']})
    freeze(args.root, tasks, references, sources, args.per_suite)


def freeze(root, tasks, references, sources, per_suite):
    if len(tasks) != len(sources) * per_suite or len({row['id'] for row in tasks}) != len(tasks):
        raise ValueError('Final unique-case denominator differs')
    actor = root / 'inputs/tasks.jsonl'
    actor.parent.mkdir(parents=True, exist_ok=True)
    actor.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in tasks))
    (root / 'private_references').mkdir(exist_ok=True)
    (root / 'private_references/tasks.jsonl').write_text(
        ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in references))
    manifest = {'name': 'RadarBench-' + str(len(tasks)) + '-v1', 'created_at': time.time(),
                'tasks_sha256': sha(actor), 'cases': len(tasks), 'per_suite': per_suite,
                'selection': 'fixed hash, equal coverage of pre-existing official editing categories',
                'selection_seed': SEED, 'source_groups': len({row['source_group'] for row in tasks}),
                'sources': sources, 'purpose': 'balanced diagnostic screening; not full-benchmark SOTA',
                'input': 'one source RGB image and original instruction; no target, mask or code',
                'source_normalization': 'prepared RGB; preserve aspect ratio; max side 1024; no upscaling',
                'actor_output_tokens': 8192, 'outputs_per_case': 1,
                'original_EditVal200_protocol_unchanged': True,
                'script_sha256': sha(__file__)}
    write(root / 'inputs/manifest.json', manifest)
    print(json.dumps(manifest, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
