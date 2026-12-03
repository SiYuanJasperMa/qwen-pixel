"""Extract training-only source prompts; never expose SFT answers or target images."""
import argparse
import collections
import hashlib
import json
from pathlib import Path


def task_from_row(row):
    meta = row.get('meta', {})
    if (meta.get('split') != 'train' or meta.get('mode') != 'rft'
            or meta.get('target_informed') is True or meta.get('final_qualified') is not True):
        return None
    instruction = meta.get('original_instruction')
    if not instruction or not meta.get('source_rgb_sha256') or not meta.get('source_sha256'):
        raise ValueError('Missing source-only training provenance')
    task = {'id': row['id'], 'original_task_id': meta['task_id'], 'split': 'train',
            'dataset': meta['dataset'], 'image': row['image'], 'instruction': instruction,
            'source_sha256': meta['source_sha256'], 'source_rgb_sha256': meta['source_rgb_sha256'],
            'construction_mode': 'rft', 'no_target_input': True}
    return task


def balanced_diagnostic(tasks, count=16, seed=42):
    buckets = collections.defaultdict(list)
    for task in tasks:
        buckets[task['dataset']].append(task)
    for bucket in buckets.values():
        bucket.sort(key=lambda t: hashlib.sha256(f'{seed}/{t["id"]}'.encode()).hexdigest())
    selected = []; used_sources = set()
    while len(selected) < count:
        before = len(selected)
        for dataset in sorted(buckets):
            bucket = buckets[dataset]
            while bucket and bucket[0]['source_rgb_sha256'] in used_sources:
                bucket.pop(0)
            if bucket and len(selected) < count:
                task = bucket.pop(0); selected.append(task); used_sources.add(task['source_rgb_sha256'])
        if len(selected) == before:
            raise ValueError('Not enough distinct training sources')
    return selected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--data-sha256', required=True)
    parser.add_argument('--validation', type=Path, required=True)
    parser.add_argument('--validation-sha256', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError('Fresh manifest directory required')
    audit = json.loads((args.data.parent/'manifest.json').read_text())
    if not (audit.get('final_frozen') is True and audit.get('all_tests_protected') is True
            and audit.get('train_sha256') == args.data_sha256
            and set(audit.get('full_test_protection', {})) == {'magicbrush','emu_edit','gedit','pie_bench','imgedit'}
            and all(audit['full_test_protection'].values())):
        raise ValueError('Training provenance lacks complete frozen test protection')
    validation_bytes = args.validation.read_bytes()
    if hashlib.sha256(validation_bytes).hexdigest() != args.validation_sha256:
        raise ValueError('Validation manifest changed')
    from PIL import Image
    protected = set()
    for value in validation_bytes.decode().splitlines():
        row = json.loads(value)
        with Image.open(row['image']) as image:
            rgb = image.convert('RGB')
            protected.add(hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest())
    tasks = []; seen = set(); data_hash = hashlib.sha256(); rows = 0
    with args.data.open('rb') as source:
        for raw in source:
            data_hash.update(raw)
            if not raw.strip(): continue
            rows += 1; task = task_from_row(json.loads(raw))
            if task is None: continue
            if task['source_rgb_sha256'] in protected:
                raise ValueError('Protected validation source in training tasks')
            key = (task['source_rgb_sha256'], task['instruction'])
            if key in seen: continue
            seen.add(key); tasks.append(task)
    if data_hash.hexdigest() != args.data_sha256 or rows != audit['training_rows']:
        raise ValueError('Frozen training file changed')
    diagnostic = balanced_diagnostic(tasks)
    args.out.mkdir(parents=True)
    hashes = {}
    for name, values in [('tasks.jsonl', tasks), ('diagnostic16.jsonl', diagnostic)]:
        raw = ''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in values).encode()
        (args.out/name).write_bytes(raw); hashes[name] = hashlib.sha256(raw).hexdigest()
    manifest = {'status': 'prepared_training_only', 'training_data_sha256': args.data_sha256,
        'validation_sha256': args.validation_sha256, 'source_training_rows': rows,
        'task_count': len(tasks), 'diagnostic_task_count': len(diagnostic), 'rollouts_per_group': 8,
        'datasets': dict(collections.Counter(t['dataset'] for t in tasks)),
        'diagnostic_datasets': dict(collections.Counter(t['dataset'] for t in diagnostic)),
        'unique_source_images': len({t['source_rgb_sha256'] for t in tasks}),
        'task_files_sha256': hashes, 'answer_fields_exported': False, 'target_fields_exported': False,
        'source_only_rft': True, 'all_tests_protected': True,
        'protection_evidence': 'frozen SFT audit plus independently checked 200 validation RGB sources',
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'rl_started': False}
    (args.out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(manifest))


if __name__ == '__main__': main()
