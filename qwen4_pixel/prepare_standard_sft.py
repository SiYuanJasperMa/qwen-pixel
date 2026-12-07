"""Lossless conversion of the frozen source-only dataset to ms-swift messages."""
import argparse
import hashlib
import json
from pathlib import Path
import random


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--sha256', required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    data = args.source.read_bytes()
    if hashlib.sha256(data).hexdigest() != args.sha256:
        raise ValueError('Frozen source dataset differs')
    original = [json.loads(line) for line in data.splitlines() if line.strip()]
    if len(original) != 20120 or len({r['id'] for r in original}) != len(original):
        raise ValueError('Expected the frozen 20,120 unique supervised rows')
    if (args.output / 'manifest.json').exists():
        raise ValueError('Converted dataset already frozen')
    args.output.mkdir(parents=True, exist_ok=True)
    converted = []
    for row in original:
        image = Path(row['image'])
        if not image.is_absolute() or not image.is_file():
            raise ValueError('Source image unavailable: ' + str(image))
        converted.append({'messages': [
            {'role': 'system', 'content': row['system']},
            {'role': 'user', 'content': '<image>' + row['instruction']},
            {'role': 'assistant', 'content': row['answer']}], 'images': [str(image)]})
    order = list(range(len(converted)))
    random.Random(42).shuffle(order)
    manifest = {'source': str(args.source), 'source_sha256': args.sha256,
                'rows': len(converted), 'source_only': True,
                'answers_changed': False, 'input_order': 'source image, instruction',
                'task_metadata_not_forwarded': True, 'splits': {}}
    for name, indices in [('train', range(len(converted))), ('smoke64', order[:64])]:
        indices = list(indices)
        path = args.output / (name + '.jsonl')
        path.write_text(''.join(json.dumps(converted[i], ensure_ascii=False) + '\n' for i in indices))
        ids = args.output / (name + '_ids.json')
        ids.write_text(json.dumps([original[i]['id'] for i in indices]) + '\n')
        manifest['splits'][name] = {'rows': len(indices), 'file': str(path),
                                    'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest), flush=True)


if __name__ == '__main__':
    main()
