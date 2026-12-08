"""Prepare protected source-only RFT prompts and an exact-scope SFT adapter for GRPO."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import random
import sys

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from qwen4_pixel.io import sha, write


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--sft', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--count', type=int, default=512)
    a = p.parse_args()
    if a.out.exists():
        raise ValueError('Fresh RL input directory required')
    plan = json.loads((a.sft / 'main_experiment_plan.json').read_text())
    manifest = json.loads((a.sft / 'data/manifest.json').read_text())
    if sha(manifest['source']) != manifest['source_sha256'] or sha(plan['training_file']) != plan['training_data_sha256']:
        raise ValueError('Frozen SFT input changed')
    source = [json.loads(l) for l in Path(manifest['source']).read_text().splitlines()]
    converted = [json.loads(l) for l in Path(plan['training_file']).read_text().splitlines()]
    benchmark = [json.loads(l) for l in (a.sft.parent / 'radar_bench500_v1/inputs/tasks.jsonl').read_text().splitlines()]
    protected = {r['source_sha256'] for r in benchmark}
    if len(source) != len(converted) or len(source) != 20120:
        raise ValueError('SFT row correspondence changed')
    buckets, seen, hashes = collections.defaultdict(list), set(), {}
    for raw, encoded in zip(source, converted):
        meta = raw.get('meta', {})
        if meta.get('split') != 'train' or meta.get('mode', meta.get('generation_mode')) != 'rft' or meta.get('final_qualified') is not True:
            continue
        instruction = meta.get('original_instruction') or meta.get('instruction')
        if not isinstance(instruction, str) or not instruction.strip():
            continue
        images = encoded.get('images', [])
        if len(images) != 1 or images[0] != raw['image']:
            raise ValueError('Converted source image differs')
        image = raw['image']
        digest = meta.get('source_sha256')
        if not isinstance(digest, str) or len(digest) != 64:
            continue
        if digest in protected or (digest, instruction) in seen:
            continue
        messages = [r for r in encoded['messages'] if r['role'] in ('system', 'user')]
        if [r['role'] for r in messages] != ['system', 'user']:
            raise ValueError('Exactly the SFT source-only prompt is required')
        seen.add((digest, instruction))
        task = {'id': raw['id'], 'image': image, 'instruction': instruction,
                'source_sha256': digest, 'split': 'train', 'construction_mode': 'rft',
                'no_target_input': True, 'dataset': meta.get('dataset', raw.get('task', 'unknown'))}
        if len(buckets[task['dataset']]) < a.count:
            buckets[task['dataset']].append({'messages': messages, 'images': images,
                                            'solution': json.dumps(task, ensure_ascii=False)})
    rng = random.Random(123)
    for rows in buckets.values():
        rng.shuffle(rows)
    rows = []
    while len(rows) < a.count and any(buckets.values()):
        for name in sorted(buckets):
            if buckets[name] and len(rows) < a.count:
                rows.append(buckets[name].pop())
    if len(rows) != a.count:
        raise ValueError('Not enough unique, qualified RFT training prompts')
    a.out.mkdir(parents=True)
    tasks = [json.loads(row['solution']) for row in rows]
    for task in tasks:
        image = task['image']
        if image not in hashes:
            hashes[image] = sha(image)
        if hashes[image] != task['source_sha256']:
            raise ValueError('Selected training image changed')
    (a.out / 'train.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
    (a.out / 'tasks.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in tasks))
    spec = next(r for r in json.loads((a.sft / 'eval/specs.json').read_text()) if r['name'] == 'Qwen4-LoRA-r128-step4500')
    original = a.sft / spec['adapter']
    from safetensors import safe_open
    with safe_open(str(original / 'adapter_model.safetensors'), framework='pt') as weights:
        keys = list(weights.keys())
    targets = sorted({k.rsplit('.lora_', 1)[0].removeprefix('base_model.model.') for k in keys})
    config = json.loads((original / 'adapter_config.json').read_text())
    if config['r'] != 128 or config['lora_alpha'] != 256:
        raise ValueError('Selected SFT adapter configuration changed')
    config['target_modules'] = targets
    adapter = a.out / 'adapter_scope'
    adapter.mkdir()
    write(adapter / 'adapter_config.json', config)
    (adapter / 'adapter_model.safetensors').symlink_to(original / 'adapter_model.safetensors')
    write(a.out / 'manifest.json', {'rows': len(rows), 'source_sha256': manifest['source_sha256'],
          'train_sha256': sha(a.out / 'train.jsonl'), 'tasks_sha256': sha(a.out / 'tasks.jsonl'),
          'source_checkpoint': spec['checkpoint'], 'original_adapter': str(original),
          'adapter_weights_reused': True, 'exact_target_modules': len(targets),
          'source_only': True, 'teacher_answers_removed': True, 'benchmark_images_excluded': True,
          'datasets': dict(collections.Counter(t['dataset'] for t in tasks))})
    print(json.dumps(json.loads((a.out / 'manifest.json').read_text())), flush=True)


if __name__ == '__main__':
    main()
