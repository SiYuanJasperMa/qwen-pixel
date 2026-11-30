"""Single-output Qwen-Image-2.1 baseline on an immutable case manifest."""
import os
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'
import sys
sys.dont_write_bytecode = True
import argparse
import hashlib
import json
from pathlib import Path
import time
from runtime_bootstrap import configure

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-view', required=True)
    parser.add_argument('--tasks', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--shard-id', type=int, default=0)
    parser.add_argument('--shards', type=int, default=1)
    parser.add_argument('--steps', type=int, default=40)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--limit', type=int, default=0)
    args = parser.parse_args()
    configure()
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    import torch
    import diffusers
    from diffusers import QwenImage21Pipeline
    from PIL import Image
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    all_rows = [json.loads(line) for line in Path(args.tasks).read_text().splitlines()]
    if args.limit:
        all_rows = all_rows[:args.limit]
    rows = all_rows[args.shard_id::args.shards]
    identity = {
        'model_id': 'Qwen/Qwen-Image-2.1',
        'model_revision': 'd26bb61231c349cf6b7896fa83353113880e1ba3',
        'diffusers_commit': '8511e800261f107322073995dfd4a06ce962aa45',
        'torch': torch.__version__, 'diffusers': diffusers.__version__,
        'model_view': args.model_view, 'dtype': 'bfloat16',
        'steps': args.steps, 'seed_per_case': args.seed,
        'input': 'one source RGB image and original English instruction',
        'outputs_per_case': 1, 'gpu': args.gpu,
        'shard_id': args.shard_id, 'shards': args.shards,
        'task_manifest_sha256': hashlib.sha256(Path(args.tasks).read_bytes()).hexdigest(),
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    ready = out / f'model_ready_{args.shard_id}.json'
    started = time.monotonic()
    pipe = QwenImage21Pipeline.from_pretrained(
        args.model_view, torch_dtype=torch.bfloat16, local_files_only=True,
    ).to('cuda')
    identity['load_seconds'] = time.monotonic() - started
    ready.write_text(json.dumps(identity, indent=2) + '\n')
    print('MODEL_READY ' + json.dumps(identity), flush=True)
    counts = {'scheduled': len(rows), 'generated': 0, 'errors': 0, 'reused': 0}
    for row in rows:
        case = out / 'cases' / row['id']
        case.mkdir(parents=True, exist_ok=True)
        record_path = case / 'result.json'
        if record_path.exists():
            saved = json.loads(record_path.read_text())
            if saved.get('source_sha256') != row['source_sha256']:
                raise RuntimeError('Existing result has a different source identity')
            if saved.get('instruction') != row['instruction']:
                raise RuntimeError('Existing result has a different instruction')
            if saved.get('identity', {}).get('script_sha256') != identity['script_sha256']:
                raise RuntimeError('Existing result uses another baseline implementation')
            if saved.get('status') == 'generated' and Path(saved['image']).exists():
                counts['reused'] += 1
                continue
            raise RuntimeError('Existing failed attempt requires explicit infrastructure diagnosis')
        source = Path(row['image'])
        if hashlib.sha256(source.read_bytes()).hexdigest() != row['source_sha256']:
            raise RuntimeError('Source differs from frozen RGB input')
        image = Image.open(source).convert('RGB')
        result = {
            'id': row['id'], 'benchmark': row['benchmark'], 'edit_type': row['edit_type'],
            'source_group': row['source_group'], 'source_sha256': row['source_sha256'],
            'instruction': row['instruction'], 'identity': identity,
            'source_size': list(image.size), 'started_at': time.time(),
        }
        before = time.monotonic()
        try:
            torch.cuda.reset_peak_memory_stats()
            output = pipe(
                prompt=row['instruction'], image=image,
                width=image.width, height=image.height,
                num_inference_steps=args.steps,
                generator=torch.Generator('cuda').manual_seed(args.seed),
            ).images[0]
            native = case / 'edited_native.png'
            output.save(native)
            if output.mode == 'RGBA':
                white = Image.new('RGBA', output.size, (255, 255, 255, 255))
                rgb = Image.alpha_composite(white, output).convert('RGB')
                rgb_path = case / 'edited_rgb.png'
                rgb.save(rgb_path)
                result['judge_conversion'] = 'RGBA composited over white; native output retained'
            else:
                rgb_path = native
            result.update(status='generated', image=str(rgb_path), native_image=str(native),
                          native_mode=output.mode, native_size=list(output.size),
                          output_sha256=hashlib.sha256(native.read_bytes()).hexdigest(),
                          peak_memory_GiB=torch.cuda.max_memory_allocated()/2**30)
            counts['generated'] += 1
        except Exception as exc:
            result.update(status='generation_error', error_type=type(exc).__name__, error=str(exc)[:1200])
            counts['errors'] += 1
        result['generation_seconds'] = time.monotonic() - before
        record_path.write_text(json.dumps(result, indent=2) + '\n')
        (out / f'progress_{args.shard_id}.json').write_text(json.dumps(counts, indent=2) + '\n')
        print(json.dumps({k: result.get(k) for k in ['id', 'status', 'generation_seconds', 'error_type']}), flush=True)
        if result['status'] != 'generated':
            raise RuntimeError('Baseline stopped after an infrastructure/generation error; no silent retry')
    (out / f'completed_{args.shard_id}.json').write_text(json.dumps(counts, indent=2) + '\n')
    print('SHARD_COMPLETE ' + json.dumps(counts), flush=True)

if __name__ == '__main__':
    main()
