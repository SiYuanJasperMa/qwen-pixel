"""Bind the original PIE calculator to verified local metric weights."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def configure(base):
    os.environ['QWEN_PIXEL_RUNTIME_ROOT'] = str(base)
    from runtime_bootstrap import configure as image_runtime
    image_runtime()
    sys.path.insert(0, str(base / 'runtime/pie_metrics_site'))


def build(base, device):
    import torch
    import torchmetrics
    import torchvision
    from transformers import CLIPModel, CLIPProcessor
    from torchmetrics.multimodal import CLIPScore
    from metric_vendor.dino_vision_transformer import vit_base
    from validate_metric_references import dino_state

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    folder = base / 'training_assets/pie_metric_models'
    manifest = json.loads((folder / 'verified_manifest.json').read_text())
    if manifest['status'] != 'assets_verified_not_loaded':
        raise ValueError('PIE metric assets have not been verified')
    items = {r['repo']: r for r in manifest['models']}
    if set(items) != {'openai/clip-vit-large-patch14', 'facebook/dino-vitb8'}:
        raise ValueError('PIE requires its exact CLIP-L14 and DINO-B8 models')
    for item in items.values():
        for f in item['files']:
            if sha(Path(item['folder']) / f['file']) != f['sha256']:
                raise ValueError('Verified PIE metric asset changed')
    clip_folder = Path(items['openai/clip-vit-large-patch14']['folder'])
    clip = CLIPModel.from_pretrained(clip_folder, local_files_only=True, attn_implementation='eager').float().eval()
    processor = CLIPProcessor.from_pretrained(clip_folder, local_files_only=True)
    # Preserve projected features when Transformers returns a structured output.
    image_method, text_method = clip.get_image_features, clip.get_text_features
    def tensor(result):
        return result if isinstance(result, torch.Tensor) else result.pooler_output
    clip.get_image_features = lambda *a, **kw: tensor(image_method(*a, **kw))
    clip.get_text_features = lambda *a, **kw: tensor(text_method(*a, **kw))
    dino_folder = Path(items['facebook/dino-vitb8']['folder'])
    config = json.loads((dino_folder / 'config.json').read_text())
    state = torch.load(dino_folder / 'pytorch_model.bin', map_location='cpu', weights_only=True, mmap=True)
    dino = vit_base(patch_size=8).float().eval()
    dino.load_state_dict(dino_state(state, config), strict=True)
    del state
    path = base / 'official_sources/pie_official_repo/evaluation/matrics_calculator.py'
    spec = importlib.util.spec_from_file_location('pinned_pie_calculator', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    def clip_factory(model_name_or_path):
        if model_name_or_path != 'openai/clip-vit-large-patch14':
            raise ValueError('Original calculator requested an unexpected CLIP')
        return CLIPScore(model_name_or_path=lambda: (clip, processor))
    module.CLIPScore = clip_factory
    hub_load = torch.hub.load
    def local_dino(repo, name, *args, **kwargs):
        if repo != 'facebookresearch/dino:main' or name != 'dino_vitb8':
            raise ValueError('Original calculator requested an unexpected DINO')
        return dino
    torch.hub.load = local_dino
    try:
        calculator = module.MetricsCalculator(device)
    finally:
        torch.hub.load = hub_load
    weights = base / 'runtime/torch_cache/hub/checkpoints/squeezenet1_1-b8a52dc0.pth'
    if not weights.is_file() or not sha(weights).startswith('b8a52dc0'):
        raise ValueError('Official SqueezeNet backbone checksum is not valid')
    calibration = base / 'runtime/pie_metrics_site/torchmetrics/functional/image/lpips_models/squeeze.pth'
    identity = {'calculator_sha256': sha(path), 'asset_manifest_sha256': sha(folder / 'verified_manifest.json'),
        'model_revisions': {k: v['revision'] for k, v in items.items()},
        'squeezenet_sha256': sha(weights), 'lpips_calibration_sha256': sha(calibration),
        'torch': str(torch.__version__), 'torchvision': str(torchvision.__version__),
        'torchmetrics': str(torchmetrics.__version__), 'dtype': 'float32; TF32 disabled',
        'dino_input_policy': 'original RGB float [0,255], tensor Resize(224,max_size=480), ImageNet normalization; no /255 correction',
        'clip_policy': 'original CLIPScore 0..100, official bracket cleanup, original masks',
        'lpips_policy': 'SqueezeNet; original mask in [0,1] then tensor*2-1; full-image mean'}
    return calculator, identity


def structure_matrix(calculator, image):
    """Expose the original layer-11 key self-similarity for reference validation."""
    import numpy as np
    import torch
    value = torch.from_numpy(np.asarray(image.convert('RGB'), dtype=np.float32).copy()).permute(2, 0, 1)
    loss = calculator.structure_distance_metric_calculator
    value = loss.global_transform(value.to(loss.device)).unsqueeze(0)
    return loss.extractor.get_keys_self_sim_from_input(value, layer_num=11)
