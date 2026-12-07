"""Stage additional controllable edits on already protected training-only sources.

These are new instructions and synthetic targets, not retries of teacher answers.
They accumulate separately from the frozen main SFT dataset.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from PIL import Image, ImageEnhance, ImageOps
from qwen4_pixel.io import sha, write
from benchmarks.five_suite_20261128.prepare_cpu_production_v6 import image_keys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--sources', type=int, default=128)
    args = parser.parse_args()
    root = args.root.resolve()
    directory = root / 'inputs/continuation_photometric_v1'
    manifest = directory / 'manifest.json'
    if manifest.exists():
        print(manifest.read_text())
        return
    original = root / 'inputs/manifest.json'
    frozen = json.loads(original.read_text())
    protection_file = root / 'inputs/protection.json'
    if sha(protection_file) != frozen['protection_sha256']:
        raise ValueError('Full benchmark protection changed')
    protection = json.loads(protection_file.read_text())
    exact, near = set(protection['exact_rgb_sha256']), protection['dhash64']
    tasks = []
    for entry in frozen['shards']:
        path = Path(entry['path'])
        if sha(path) != entry['sha256']:
            raise ValueError('Original training task inputs changed')
        tasks.extend(json.loads(line) for line in path.read_text().splitlines() if line.strip())
    tasks.sort(key=lambda t: hashlib.sha256(t['id'].encode()).hexdigest())
    transforms = [
        ('brightness80', 'Reduce the overall brightness to 80% of its original value. Keep the image dimensions, all content and the layout unchanged.', lambda im: ImageEnhance.Brightness(im).enhance(.8)),
        ('contrast120', 'Increase the overall contrast to 120% of its original value. Keep the image dimensions, all content and the layout unchanged.', lambda im: ImageEnhance.Contrast(im).enhance(1.2)),
        ('saturation30', 'Reduce color saturation to 30% of its original value. Keep the image dimensions, all content and the layout unchanged.', lambda im: ImageEnhance.Color(im).enhance(.3)),
        ('desaturate', 'Fully desaturate the image to grayscale while keeping RGB output. Keep the image dimensions, all content and the layout unchanged.', lambda im: ImageOps.grayscale(im).convert('RGB')),
    ]
    directory.mkdir(parents=True, exist_ok=True)
    seen, selected = set(), []
    for task in tasks:
        if task['split'] != 'train' or task['original_split'] != 'train':
            raise ValueError('Continuation sources must be training-only')
        source_key, _ = image_keys(task['image'])
        if source_key in seen:
            continue
        seen.add(source_key)
        with Image.open(task['image']) as source:
            image = ImageOps.exif_transpose(source).convert('RGB')
            image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
            for name, instruction, transform in transforms:
                target = directory / (source_key + '_' + name + '.png')
                transform(image).save(target)
                x, y = image_keys(target)
                if x in exact or any((y ^ n).bit_count() <= 4 for n in near):
                    target.unlink()
                    continue
                selected.append({**task, 'id': task['id'] + '__controlled_' + name + '_v1',
                    'instruction': instruction, 'target_image': str(target),
                    'origin': {'parent': task['origin'], 'parent_task_id': task['id'],
                               'target_construction': 'Pillow deterministic ' + name,
                               'source_manifest_sha256': sha(original)},
                    'production_family_v6': 'photometric', 'augmentation': name})
        if len(seen) == args.sources:
            break
    shards = []
    for index in range(4):
        path = directory / ('tasks_shard_' + str(index) + '.jsonl')
        rows = selected[index::4]
        path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
        shards.append({'index': index, 'path': str(path), 'tasks': len(rows), 'sha256': sha(path)})
    receipt = {'at': time.time(), 'source_images': len(seen), 'tasks': len(selected),
               'family': 'photometric', 'protection_sha256': sha(protection_file),
               'source_manifest_sha256': sha(original), 'shards': shards,
               'new_instructions_on_existing_training_sources': True,
               'frozen_sft_data_modified': False, 'final_audit_required': True}
    write(manifest, receipt)
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
