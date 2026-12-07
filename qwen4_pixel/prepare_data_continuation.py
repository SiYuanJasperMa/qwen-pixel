"""Stage additional controllable edits on already protected training-only sources.

These are new instructions and synthetic targets, not retries of teacher answers.
They accumulate separately from the frozen main SFT dataset.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path
import sys
import time

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from PIL import Image, ImageEnhance, ImageOps
from qwen4_pixel.io import sha, write
from benchmarks.five_suite_20261128.prepare_cpu_production_v6 import image_keys


def local_edit(image, bounds, operation):
    box = tuple(int(fraction * size) for fraction, size in zip(bounds, [image.width, image.height] * 2))
    result = image.copy()
    result.paste(operation(image.crop(box)), box[:2])
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--sources', type=int, default=128)
    parser.add_argument('--offset', type=int, default=0)
    parser.add_argument('--kind', choices=['global', 'local'], default='global')
    parser.add_argument('--round-name', default='continuation_photometric_v1')
    args = parser.parse_args()
    root = args.root.resolve()
    if args.sources < 1 or args.offset < 0 or not re.fullmatch(r'[a-z0-9_]{1,64}', args.round_name):
        raise ValueError('A positive source count, nonnegative offset and safe round name are required')
    directory = root / 'inputs' / args.round_name
    manifest = directory / 'manifest.json'
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        if (saved.get('kind', 'global') != args.kind or saved.get('source_offset', 0) != args.offset
                or saved['source_images'] != args.sources):
            raise ValueError('This immutable round has different source or operation settings')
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
    regions = {}
    if args.kind == 'local':
        regions = {'left_brightness80': [0, 0, .5, 1], 'center_desaturate': [.25, .25, .75, .75],
                   'top_contrast120': [0, 0, 1, .5], 'bottom_right_saturation30': [.5, .5, 1, 1]}
        transforms = [
            ('left_brightness80', 'Reduce brightness to 80% of its original value in the left half of the image only. Keep every pixel outside that half exactly unchanged, and preserve image dimensions and all content.', lambda im: local_edit(im, regions['left_brightness80'], lambda crop: ImageEnhance.Brightness(crop).enhance(.8))),
            ('center_desaturate', 'Fully desaturate only the central rectangle bounded by 25% and 75% of image width and height, keeping RGB output. Keep every pixel outside that rectangle exactly unchanged and preserve all content.', lambda im: local_edit(im, regions['center_desaturate'], lambda crop: ImageOps.grayscale(crop).convert('RGB'))),
            ('top_contrast120', 'Increase contrast to 120% of its original value in the top half of the image only. Keep every pixel outside that half exactly unchanged, and preserve image dimensions and all content.', lambda im: local_edit(im, regions['top_contrast120'], lambda crop: ImageEnhance.Contrast(crop).enhance(1.2))),
            ('bottom_right_saturation30', 'Reduce color saturation to 30% of its original value in the bottom-right quarter of the image only. Keep every pixel outside that quarter exactly unchanged, and preserve image dimensions and all content.', lambda im: local_edit(im, regions['bottom_right_saturation30'], lambda crop: ImageEnhance.Color(crop).enhance(.3))),
        ]
    directory.mkdir(parents=True, exist_ok=True)
    seen, selected = set(), []
    for task in tasks:
        if task['split'] != 'train' or task['original_split'] != 'train':
            raise ValueError('Continuation sources must be training-only')
        source_key, source_near = image_keys(task['image'])
        if source_key in exact or any((source_near ^ n).bit_count() <= 4 for n in near):
            raise ValueError('Protected benchmark source entered continuation input')
        if source_key in seen:
            continue
        seen.add(source_key)
        if len(seen) <= args.offset:
            continue
        with Image.open(task['image']) as source:
            image = ImageOps.exif_transpose(source).convert('RGB')
            image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
            for name, instruction, transform in transforms:
                target = directory / (source_key + '_' + name + '.png')
                result = transform(image)
                if args.kind == 'local':
                    import numpy as np
                    bounds = regions[name]
                    box = tuple(int(fraction * size) for fraction, size in zip(bounds, [image.width, image.height] * 2))
                    mask = np.ones((image.height, image.width), dtype=bool)
                    mask[box[1]:box[3], box[0]:box[2]] = False
                    if not np.array_equal(np.asarray(image)[mask], np.asarray(result)[mask]):
                        raise ValueError('Synthetic local edit changed pixels outside the requested region')
                result.save(target)
                x, y = image_keys(target)
                if x in exact or any((y ^ n).bit_count() <= 4 for n in near):
                    target.unlink()
                    continue
                selected.append({**task, 'id': task['id'] + '__controlled_' + name + '_v1',
                    'instruction': instruction, 'target_image': str(target),
                    'origin': {'parent': task['origin'], 'parent_task_id': task['id'],
                               'target_construction': 'Pillow deterministic ' + name,
                               'source_manifest_sha256': sha(original)},
                    'production_family_v6': 'photometric', 'augmentation': name,
                    'edit_region_relative': regions.get(name), 'construction_round': args.round_name})
        if len(seen) == args.offset + args.sources:
            break
    if len(seen) != args.offset + args.sources:
        raise ValueError('The protected training pool does not contain enough fresh sources')
    if args.kind == 'local':
        selected.sort(key=lambda row: hashlib.sha256(row['id'].encode()).hexdigest())
    shards = []
    for index in range(4):
        path = directory / ('tasks_shard_' + str(index) + '.jsonl')
        rows = selected[index::4]
        path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
        shards.append({'index': index, 'path': str(path), 'tasks': len(rows), 'sha256': sha(path)})
    receipt = {'at': time.time(), 'source_images': args.sources, 'source_offset': args.offset,
               'kind': args.kind, 'round_name': args.round_name, 'tasks': len(selected),
               'family': 'photometric', 'protection_sha256': sha(protection_file),
               'source_manifest_sha256': sha(original), 'shards': shards,
               'new_instructions_on_existing_training_sources': True,
               'frozen_sft_data_modified': False, 'final_audit_required': True,
               'outside_region_pixel_preservation_verified': args.kind == 'local'}
    write(manifest, receipt)
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
