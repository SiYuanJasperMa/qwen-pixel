"""Emu paper definitions on saved outputs; explicit B/32 and S/16 reproduction."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
BASE = Path(__file__).resolve().parent


def read(path):
    try:
        return json.loads(Path(path).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def cosine(a, b):
    import numpy as np
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denominator <= 0:
        raise ValueError('Zero-norm encoder feature')
    value = float(np.dot(a, b) / denominator)
    if not np.isfinite(value):
        raise ValueError('Nonfinite metric')
    return max(-1., min(1., value))


def directional(a, b, c, d):
    """Cosine of changes between unit image and unit caption embeddings."""
    import numpy as np
    vectors = []
    for value in [a, b, c, d]:
        norm = float(np.linalg.norm(value))
        if norm <= 0:
            raise ValueError('Zero-norm encoder feature')
        vectors.append(value / norm)
    image_delta, text_delta = vectors[1] - vectors[0], vectors[3] - vectors[2]
    ni, nt = float(np.linalg.norm(image_delta)), float(np.linalg.norm(text_delta))
    # torch.cosine_similarity's explicit eps convention: exact no-op gives zero.
    value = float(np.dot(image_delta, text_delta) / (max(ni, 1e-8) * max(nt, 1e-8)))
    if not np.isfinite(value):
        raise ValueError('Nonfinite directional metric')
    return max(-1., min(1., value)), ni == 0., nt == 0.


def pixel_l1(source, edited):
    import numpy as np
    from PIL import Image
    a, b = source.convert('RGB'), edited.convert('RGB')
    native = b.size
    if b.size != a.size:
        b = b.resize(a.size, Image.Resampling.BICUBIC)
    value = float(np.abs(np.asarray(a, dtype=np.float64) / 255. -
                        np.asarray(b, dtype=np.float64) / 255.).mean())
    return value, {'source_size': list(a.size), 'native_output_size': list(native),
                   'evaluation_resized': native != a.size, 'interpolation': 'PIL BICUBIC'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--models', nargs='+', default=['Qwen-Image-2.1', 'GPT-6.1-Sol'])
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    base = args.project / 'benchmarks/five_suite_20261128'
    os.environ['QWEN_PIXEL_RUNTIME_ROOT'] = str(base)
    from runtime_bootstrap import configure
    configure()
    sys.path.insert(0, str(BASE.parents[1]))
    import numpy as np
    import torch
    from PIL import Image
    from scripts.collect_formal_progress import generation_root, MODELS
    from score_learned_magicbrush import preprocess
    from validate_metric_references import clip_state, dino_state
    from metric_vendor.openai_clip_model import build_model
    from metric_vendor.dino_vision_transformer import vit_small

    if any(m not in MODELS for m in args.models):
        raise ValueError('Unknown formal editing model')
    text_assets = base / 'training_assets/emu_metric_text_v1'
    verified = read(text_assets / 'validation.json')
    reference_file = base / 'runs/metric_reference_validation_v4.json'
    reference = read(reference_file)
    if verified.get('status') != 'passed' or reference.get('status') != 'passed':
        raise ValueError('Caption and both encoder references must pass first')
    tasks_file = base / 'inputs/emu_edit_test/tasks.jsonl'
    captions_file = text_assets / 'captions.jsonl'
    if sha(tasks_file) != verified['tasks_sha256'] or sha(captions_file) != verified['captions_sha256']:
        raise ValueError('Frozen test identity changed')
    tasks = [json.loads(x) for x in tasks_file.read_text().splitlines()]
    captions = [json.loads(x) for x in captions_file.read_text().splitlines()]
    if len(tasks) != 3589 or len(captions) != 3589 or len({t['id'] for t in tasks}) != 3589:
        raise ValueError('Incomplete Emu test denominator')
    if [t['id'] for t in tasks] != [r['case_id'] for r in captions]:
        raise ValueError('Caption order differs')
    manifest = read(base / 'training_assets/metric_models/verified_manifest.json')
    sources = {r['repo']: r for r in manifest['models']}
    identity = {'protocol': 'emu_paper_definitions_clip_b32_dino_s16_v1', 'benchmark': 'Emu Edit',
                'scheduled': 3589, 'tasks_sha256': sha(tasks_file), 'captions_sha256': sha(captions_file),
                'caption_validation_sha256': sha(text_assets / 'validation.json'),
                'reference_validation_sha256': sha(reference_file), 'paper_sha256': verified['paper_sha256'],
                'script_sha256': sha(Path(__file__)),
                'preprocess_sha256': sha(BASE / 'score_learned_magicbrush.py'),
                'encoder_helper_sha256': sha(BASE / 'validate_metric_references.py'),
                'metric_revisions': {k: v['revision'] for k, v in sources.items()},
                'comparison_scope': 'Emu paper Sec.5.1 definitions; our fixed CLIP ViT-B/32 and DINO ViT-S/16 reproduction; not an exact original leaderboard reproduction',
                'metric_definitions': {'clip_im': 'cosine(source image, output image)',
                    'dino': 'cosine(source image, output image)',
                    'clip_out': 'cosine(output image, official output caption)',
                    'clip_dir': 'cosine(unit output image - unit source image, unit output caption - unit input caption); eps 1e-8 per norm; exact zero delta returns 0',
                    'l1': 'mean RGB absolute distance on [0,1], source canvas; BICUBIC output resize for pixel evaluation only'},
                'encoder_preprocessing': 'official encoder resize/center crop; no target image',
                'dtype': 'float32 encoders; TF32 disabled; float64 pixel accumulation',
                'device': args.device, 'caption_policy': 'official original captions, evaluation only; never editor input'}
    previous = read(args.out / 'identity.json')
    if previous and previous != identity:
        raise ValueError('Preserve previous metric namespace on identity change')
    write(args.out / 'identity.json', identity)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    encoders = {}
    for name, kind in [('openai/clip-vit-base-patch32', 'clip'), ('facebook/dino-vits16', 'dino')]:
        item = sources[name]
        folder = Path(item['folder'])
        weights = folder / 'pytorch_model.bin'
        expected = next(r['sha256'] for r in item['files'] if r['file'] == 'pytorch_model.bin')
        if sha(weights) != expected:
            raise ValueError('Metric encoder weights changed')
        state = torch.load(weights, map_location='cpu', weights_only=True, mmap=True)
        config = read(folder / 'config.json')
        if kind == 'clip':
            model = build_model(clip_state(state, config)).float().eval()
        else:
            model = vit_small(patch_size=16).float().eval()
            model.load_state_dict(dino_state(state, config), strict=True)
        encoders[kind] = model.to(args.device)
        del state
    text_cache = args.out / 'text_features.npy'
    if text_cache.is_file():
        texts = np.load(text_cache, allow_pickle=False)
    else:
        vectors = []
        sequences = [r[key + '_token_ids'] for r in captions for key in ['input_caption', 'output_caption']]
        with torch.inference_mode():
            for offset in range(0, len(sequences), 64):
                subset = sequences[offset:offset + 64]
                ids = torch.zeros(len(subset), 77, dtype=torch.long, device=args.device)
                for index, seq in enumerate(subset):
                    ids[index, :len(seq)] = torch.tensor(seq, device=args.device)
                vectors.append(encoders['clip'].encode_text(ids).float().cpu().numpy())
        texts = np.concatenate(vectors).reshape(3589, 2, 512)
        temporary = text_cache.with_suffix('.tmp')
        with temporary.open('wb') as stream:
            np.save(stream, texts, allow_pickle=False)
        temporary.replace(text_cache)
    if texts.shape != (3589, 2, 512) or not np.isfinite(texts).all():
        raise ValueError('Invalid text feature cache')
    print(json.dumps({'EMU_METRIC_MODELS_READY': identity}), flush=True)

    def feature(path, kind):
        digest = sha(path)
        key = hashlib.sha256((identity['protocol'] + identity['reference_validation_sha256'] + kind + digest).encode()).hexdigest()
        cache = args.out / 'features' / kind / (key + '.npy')
        if cache.is_file():
            result = np.load(cache, allow_pickle=False)
        else:
            with Image.open(path) as image:
                batch = preprocess(image, 'clip_i' if kind == 'clip' else 'dino').unsqueeze(0).to(args.device)
            with torch.inference_mode():
                output = encoders[kind].encode_image(batch) if kind == 'clip' else encoders[kind](batch)
            result = output.float().cpu().numpy()[0]
            cache.parent.mkdir(parents=True, exist_ok=True)
            temporary = cache.with_suffix('.tmp')
            with temporary.open('wb') as stream:
                np.save(stream, result, allow_pickle=False)
            temporary.replace(cache)
        if result.shape != ((512,) if kind == 'clip' else (384,)) or not np.isfinite(result).all():
            raise ValueError('Invalid image feature cache')
        return result, digest

    while True:
        for model_name in args.models:
            for index, task in enumerate(tasks[:args.limit] if args.limit else tasks):
                path = args.out / model_name / (task['id'] + '.json')
                if read(path).get('status') == 'computed':
                    continue
                generation = read(generation_root(base, 'emu_edit', model_name) / task['id'] / 'result.json')
                if not generation:
                    continue
                row = {'case_id': task['id'], 'source_group': task['source_group'], 'source_sha256': task['source_sha256'],
                       'model': model_name, 'edit_type': task['edit_type'], 'updated': time.time()}
                try:
                    if generation.get('source_sha256') != task['source_sha256'] or generation.get('instruction') != task['instruction']:
                        raise ValueError('Generation input differs from frozen test')
                    output = generation.get('image') or (generation.get('execution') or {}).get('output')
                    if not output or not Path(output).is_file():
                        row['status'] = 'output_unavailable'
                    else:
                        source = Path(task['image'])
                        a, digest = feature(source, 'clip')
                        if digest != task['source_sha256']:
                            raise ValueError('Frozen source image changed')
                        b, output_sha = feature(Path(output), 'clip')
                        c, _ = feature(source, 'dino')
                        d, _ = feature(Path(output), 'dino')
                        direction, zero_image, zero_text = directional(a, b, texts[index, 0], texts[index, 1])
                        with Image.open(source) as source_image, Image.open(output) as edited:
                            l1, geometry = pixel_l1(source_image, edited)
                        row.update(status='computed', output_sha256=output_sha, geometry=geometry,
                            zero_image_delta=zero_image, zero_caption_delta=zero_text,
                            metrics={'clip_im': cosine(a, b), 'dino': cosine(c, d), 'clip_out': cosine(b, texts[index, 1]),
                                     'clip_dir': direction, 'l1': l1})
                except Exception as exc:
                    row.update(status='metric_pending', error_type=type(exc).__name__, error=str(exc)[:300])
                write(path, row)
        summary = {'updated': time.time(), **identity, 'models': {}}
        for model_name in args.models:
            rows = [read(p) for p in (args.out / model_name).glob('*.json')]
            valid = [r for r in rows if r.get('status') == 'computed']
            summary['models'][model_name] = {'scheduled': 3589, 'recorded': len(rows), 'computed': len(valid),
                'output_unavailable': sum(r.get('status') == 'output_unavailable' for r in rows),
                'metric_pending': sum(r.get('status') == 'metric_pending' for r in rows),
                'generation_pending': 3589 - len(rows),
                'means': {key: sum(r['metrics'][key] for r in valid) / len(valid) if valid else None
                          for key in ['clip_im', 'dino', 'clip_out', 'clip_dir', 'l1']},
                'zero_image_delta': sum(r['zero_image_delta'] for r in valid),
                'zero_caption_delta': sum(r['zero_caption_delta'] for r in valid),
                'all_outputs_computed': len(valid) == 3589}
        write(args.out / 'summary.json', summary)
        print(json.dumps(summary), flush=True)
        if args.once:
            break
        time.sleep(600)


if __name__ == '__main__':
    main()
