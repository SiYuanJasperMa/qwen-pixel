"""Append a fully verified data delta without changing the active training file."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import shutil
import time


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 ** 2), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--delta', type=Path, required=True)
    p.add_argument('--delta-readback', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--receipt', type=Path, required=True)
    p.add_argument('--registry-pointer', type=Path, required=True)
    args = p.parse_args()
    base, delta, verified = read(args.base / 'manifest.json'), read(args.delta / 'manifest.json'), read(args.delta_readback)
    for manifest in [base, delta]:
        if not manifest.get('final_frozen') or not manifest.get('all_tests_protected'):
            raise ValueError('Source snapshot is not fully frozen and protected')
    if verified['status'] != 'passed' or verified['train_sha256'] != delta['train_sha256']:
        raise ValueError('Delta readback does not match final audited data')
    files = [args.base / 'train.jsonl', args.delta / 'train.jsonl']
    expected = [base['train_sha256'], delta['train_sha256']]
    if [sha(path) for path in files] != expected:
        raise ValueError('Source training bytes differ')
    ids, seen, added, sources = set(), set(), set(), set()
    datasets, modes = collections.Counter(), collections.Counter()
    count = 0
    for file_number, path in enumerate(files):
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                if row['id'] in ids:
                    raise ValueError('Duplicate supervision ID: ' + row['id'])
                ids.add(row['id'])
                meta = row['meta']
                key = hashlib.sha256(json.dumps({k: row[k] for k in ['system', 'instruction', 'answer']}, sort_keys=True).encode()
                    + meta['source_sha256'].encode() + meta['mode'].encode()).hexdigest()
                if file_number and (key in seen or key in added):
                    raise ValueError('Delta repeats existing supervision: ' + row['id'])
                (added if file_number else seen).add(key)
                datasets[meta['dataset']] += 1
                modes[meta['mode']] += 1
                sources.add(meta['source_rgb_sha256'])
                count += 1
    if count != base['training_rows'] + delta['training_rows']:
        raise ValueError('Source row counts differ')
    args.output.mkdir(exist_ok=False)
    output = args.output / 'train.jsonl'
    with output.open('wb') as destination:
        for path in files:
            with path.open('rb') as source:
                shutil.copyfileobj(source, destination, 8 * 1024 ** 2)
    if [sha(path) for path in files] != expected:
        raise ValueError('Source data changed during freezing')
    digest = sha(output)
    manifest = {**base, 'training_rows': count, 'train_sha256': digest,
        'qualified_delta_rows': count - base['base_training_rows'], 'added_rows': count - base['base_training_rows'],
        'fresh_qualified_rows': base['fresh_qualified_rows'] + delta['training_rows'],
        'one_pass_assistant_tokens': base['one_pass_assistant_tokens'] + delta['one_pass_assistant_tokens'],
        'datasets': dict(datasets), 'modes': dict(modes), 'unique_source_rgb_images': len(sources),
        'created_utc': time.time(), 'source_manifests': [str(args.base / 'manifest.json'), str(args.delta / 'manifest.json')],
        'source_manifest_hashes': [sha(args.base / 'manifest.json'), sha(args.delta / 'manifest.json')],
        'previous_next_train_sha256': expected[0], 'latest_delta_train_sha256': expected[1],
        'freeze_order': 'exact previous bytes followed by final audited delta bytes',
        'training_started': False, 'current_training_unchanged': True}
    write(args.output / 'manifest.json', manifest)
    if sha(output) != digest or read(args.output / 'manifest.json')['train_sha256'] != digest:
        raise ValueError('Frozen output readback differs')
    write(args.receipt, {'status': 'passed', 'training_rows': count, 'train_sha256': digest,
                        'previous_bytes_preserved': True, 'delta_rows': delta['training_rows'],
                        'teacher_calls_sent': 0, 'active_training_unchanged': True})
    root = args.registry_pointer.parent.parent
    write(args.registry_pointer, {'manifest_path': str((args.output / 'manifest.json').relative_to(root)),
        'readback_path': str(args.receipt.relative_to(root)), 'train_sha256': digest})
    if read(args.registry_pointer)['train_sha256'] != digest:
        raise ValueError('Snapshot registry readback differs')
    print(json.dumps({'rows': count, 'modes': dict(modes), 'sha256': digest, 'status': 'passed'}), flush=True)


if __name__ == '__main__':
    main()
