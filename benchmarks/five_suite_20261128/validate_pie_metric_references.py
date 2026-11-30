"""Validate PIE's exact metric models and original equations before benchmark scoring."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    base = args.project / 'benchmarks/five_suite_20261128'
    from pie_metric_runtime import configure, build, sha, structure_matrix
    configure(base)
    import numpy as np
    import torch
    from PIL import Image
    from transformers import ViTModel, ViTConfig
    from validate_metric_references_v4 import compare, current_hf_dino_state, clip_state
    from metric_vendor.openai_clip_model import build_model
    import lpips
    calculator, identity = build(base, args.device)
    rng = np.random.default_rng(42)
    a = Image.fromarray(rng.integers(0, 256, (512, 512, 3), dtype=np.uint8))
    b = Image.fromarray(np.clip(np.asarray(a).astype(np.int32) + 20, 0, 255).astype(np.uint8))
    assets = json.loads((base / 'training_assets/pie_metric_models/verified_manifest.json').read_text())
    items = {r['repo']: r for r in assets['models']}
    result = {'status': 'validating', 'started': time.time(), 'identity': identity,
              'script_sha256': sha(Path(__file__)), 'tests': {},
              'scope': 'seeded metric implementation fixtures; no editing model calls or test tuning'}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    def save():
        temp = args.out.with_suffix('.tmp')
        temp.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
        temp.replace(args.out)
    save()
    clip_folder = Path(items['openai/clip-vit-large-patch14']['folder'])
    state = torch.load(clip_folder / 'pytorch_model.bin', map_location='cpu', weights_only=True, mmap=True)
    config = json.loads((clip_folder / 'config.json').read_text())
    original_clip = build_model(clip_state(state, config)).float().eval().to(args.device)
    del state
    actual = calculator.clip_metric_calculator.model
    processor = calculator.clip_metric_calculator.processor
    batch = processor(images=a, return_tensors='pt')['pixel_values'].to(args.device)
    ids = torch.zeros(1, 77, dtype=torch.long, device=args.device)
    ids[0, 0], ids[0, 1], ids[0, 2] = 49406, 123, 49407
    with torch.inference_mode():
        result['tests']['clip_image_original'] = compare(actual.get_image_features(batch), original_clip.encode_image(batch), 'CLIP-L14 image')
        result['tests']['clip_text_original'] = compare(actual.get_text_features(ids), original_clip.encode_text(ids), 'CLIP-L14 text')
    del original_clip
    save()
    folder = Path(items['facebook/dino-vitb8']['folder'])
    state = torch.load(folder / 'pytorch_model.bin', map_location='cpu', weights_only=True, mmap=True)
    config = json.loads((folder / 'config.json').read_text())
    cfg = ViTConfig.from_dict(config)
    cfg.layer_norm_eps, cfg._attn_implementation = 1e-6, 'eager'
    hf = ViTModel(cfg, add_pooling_layer=False).float().eval()
    modern = any(k.startswith('layers.') for k in hf.state_dict())
    hf.load_state_dict(current_hf_dino_state(state, config, modern), strict=True)
    hf = hf.to(args.device)
    del state
    captured = []
    module = hf.layers[-1].attention.k_proj if modern else hf.encoder.layer[-1].attention.attention.key
    handle = module.register_forward_hook(lambda _, inputs, output: captured.append(output))
    value = torch.from_numpy(np.asarray(a, dtype=np.float32).copy()).permute(2, 0, 1).to(args.device)
    value = calculator.structure_distance_metric_calculator.global_transform(value).unsqueeze(0)
    with torch.inference_mode():
        hf(value)
        keys = captured[0]
        norm = keys.norm(dim=2, keepdim=True)
        similarity = (keys @ keys.transpose(1, 2)) / torch.clamp(norm @ norm.transpose(1, 2), min=1e-8)
        reference = structure_matrix(calculator, a)
        result['tests']['dino_b8_key_self_similarity'] = compare(similarity, reference, 'DINO-B8 original structure matrix')
    handle.remove()
    del hf, captured
    save()
    upstream = lpips.LPIPS(net='squeeze', verbose=False).float().eval().to(args.device)
    keep = np.ones((512, 512, 3), dtype=np.float32)
    keep[:, :256] = 0
    first = torch.from_numpy(np.asarray(a, dtype=np.float32).copy() / 255 * keep).permute(2, 0, 1).unsqueeze(0).to(args.device) * 2 - 1
    second = torch.from_numpy(np.asarray(b, dtype=np.float32).copy() / 255 * keep).permute(2, 0, 1).unsqueeze(0).to(args.device) * 2 - 1
    with torch.inference_mode():
        official = calculator.calculate_lpips(a, b, keep, keep)
        reference = float(upstream(first, second).reshape(-1)[0])
        if abs(official - reference) > 1e-4:
            raise ValueError('LPIPS-Squeeze reference mismatch')
        perfect_lpips = calculator.calculate_lpips(a, a)
        perfect_structure = float(calculator.calculate_structure_distance(a, a))
        if abs(perfect_lpips) > 1e-7 or abs(perfect_structure) > 1e-7:
            raise ValueError('Identical-image metric should be zero')
        changed_structure = float(calculator.calculate_structure_distance(a, b))
        if not np.isfinite(changed_structure) or changed_structure <= 0 or official <= 0:
            raise ValueError('Changed-image fixture did not produce positive distances')
    result['tests']['lpips_squeeze_upstream'] = {'official': official, 'reference': reference,
        'max_abs_difference': abs(official - reference), 'atol': 1e-4, 'matched': True}
    result['tests']['perfect_and_changed'] = {'perfect_lpips': perfect_lpips,
        'perfect_structure': perfect_structure, 'changed_structure': changed_structure, 'matched': True}
    result.update(status='passed', finished=time.time())
    save()
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        if '--out' in sys.argv:
            path = Path(sys.argv[sys.argv.index('--out') + 1])
            if path.is_file():
                value = json.loads(path.read_text())
                value.update(status='failed', error_type=type(exc).__name__, error=str(exc)[:600], finished=time.time())
                path.write_text(json.dumps(value, indent=2) + '\n')
        raise
