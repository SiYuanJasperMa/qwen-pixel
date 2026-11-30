"""Verify pinned HF weights against the original CLIP/DINO forward equations."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

BASE = Path(__file__).resolve().parent


def clip_state(state, config):
    import torch
    mapped = {'logit_scale': state['logit_scale']}
    pairs = {'vision_model.embeddings.patch_embedding.weight': 'visual.conv1.weight',
        'vision_model.embeddings.class_embedding': 'visual.class_embedding',
        'vision_model.embeddings.position_embedding.weight': 'visual.positional_embedding',
        'text_model.embeddings.token_embedding.weight': 'token_embedding.weight',
        'text_model.embeddings.position_embedding.weight': 'positional_embedding'}
    for old, new in pairs.items(): mapped[new] = state[old]
    for old, new in [('vision_model.pre_layrnorm', 'visual.ln_pre'),
                     ('vision_model.post_layernorm', 'visual.ln_post'),
                     ('text_model.final_layer_norm', 'ln_final')]:
        for suffix in ['weight', 'bias']: mapped[new + '.' + suffix] = state[old + '.' + suffix]
    mapped['visual.proj'] = state['visual_projection.weight'].T
    mapped['text_projection'] = state['text_projection.weight'].T
    for branch, target in [('vision_model', 'visual.transformer'), ('text_model', 'transformer')]:
        count = config['vision_config' if branch == 'vision_model' else 'text_config']['num_hidden_layers']
        for i in range(count):
            source = f'{branch}.encoder.layers.{i}'; out = f'{target}.resblocks.{i}'
            for suffix in ['weight', 'bias']:
                mapped[out + '.attn.in_proj_' + suffix] = torch.cat([state[source + '.self_attn.' + p + '_proj.' + suffix] for p in ['q', 'k', 'v']])
                for old, new in [('self_attn.out_proj', 'attn.out_proj'), ('layer_norm1', 'ln_1'),
                                 ('layer_norm2', 'ln_2'), ('mlp.fc1', 'mlp.c_fc'), ('mlp.fc2', 'mlp.c_proj')]:
                    mapped[out + '.' + new + '.' + suffix] = state[source + '.' + old + '.' + suffix]
    return mapped


def dino_state(state, config):
    import torch
    mapped = {'cls_token': state['embeddings.cls_token'], 'pos_embed': state['embeddings.position_embeddings']}
    for suffix in ['weight', 'bias']:
        mapped['patch_embed.proj.' + suffix] = state['embeddings.patch_embeddings.projection.' + suffix]
        mapped['norm.' + suffix] = state['layernorm.' + suffix]
    for i in range(config['num_hidden_layers']):
        source = f'encoder.layer.{i}'; out = f'blocks.{i}'
        for suffix in ['weight', 'bias']:
            mapped[out + '.attn.qkv.' + suffix] = torch.cat([state[source + '.attention.attention.' + p + '.' + suffix] for p in ['query', 'key', 'value']])
            for old, new in [('attention.output.dense', 'attn.proj'), ('intermediate.dense', 'mlp.fc1'),
                             ('output.dense', 'mlp.fc2'), ('layernorm_before', 'norm1'), ('layernorm_after', 'norm2')]:
                mapped[out + '.' + new + '.' + suffix] = state[source + '.' + old + '.' + suffix]
    return mapped


def compare(a, b, label):
    import torch
    # New Transformers returns a structured output with the projected feature.
    # Older releases return the tensor directly; compare the same feature in both.
    if not isinstance(a,torch.Tensor):a=a.pooler_output
    if not torch.allclose(a, b, atol=1e-4, rtol=1e-4):
        raise ValueError(f'{label} forward mismatch: maximum absolute difference {float((a-b).abs().max())}')
    return {'shape': list(a.shape), 'max_abs_difference': float((a-b).abs().max()),
            'atol': 1e-4, 'rtol': 1e-4, 'matched': True}


def current_hf_dino_state(state, config, modern):
    if not modern:return {k:v for k,v in state.items() if not k.startswith('pooler.')}
    mapped={k:v for k,v in state.items() if not k.startswith(('encoder.layer.','pooler.'))}
    pairs=[('attention.attention.query','attention.q_proj'),('attention.attention.key','attention.k_proj'),
           ('attention.attention.value','attention.v_proj'),('attention.output.dense','attention.o_proj'),
           ('intermediate.dense','mlp.fc1'),('output.dense','mlp.fc2'),
           ('layernorm_before','layernorm_before'),('layernorm_after','layernorm_after')]
    for i in range(config['num_hidden_layers']):
        for old,new in pairs:
            for suffix in ['weight','bias']:
                mapped[f'layers.{i}.{new}.{suffix}']=state[f'encoder.layer.{i}.{old}.{suffix}']
    return mapped


def main():
    p = argparse.ArgumentParser();p.add_argument('--project', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True);args = p.parse_args()
    from runtime_bootstrap import configure
    configure()
    import torch
    from transformers import CLIPConfig, CLIPModel, ViTConfig, ViTModel
    from metric_vendor.openai_clip_model import build_model
    from metric_vendor.dino_vision_transformer import vit_small
    torch.set_num_threads(1);torch.manual_seed(42)
    assets = args.project / 'benchmarks/five_suite_20261128/training_assets/metric_models'
    manifest = json.loads((assets / 'verified_manifest.json').read_text())
    if manifest['status'] != 'assets_verified_not_loaded': raise ValueError('Assets are not checksum verified')
    models = {r['repo']: r for r in manifest['models']}
    result = {'started': time.time(), 'protocol': 'pinned_original_forward_equivalence_v1',
              'scope': 'implementation validation on seeded synthetic inputs; no editing answers or benchmark scores',
              'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'torch_version': torch.__version__,
              'models': {}, 'status': 'validating'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    def save():
        tmp = args.output.with_suffix('.tmp');tmp.write_text(json.dumps(result, indent=2) + '\n');tmp.replace(args.output)
    save()
    fixture = torch.randn(2, 3, 224, 224)
    try:
        for name in ['openai/clip-vit-base-patch32', 'facebook/dino-vits16']:
            item = models[name];folder = Path(item['folder']);config = json.loads((folder / 'config.json').read_text())
            state = torch.load(folder / 'pytorch_model.bin', map_location='cpu', weights_only=True, mmap=True)
            state = {k: v for k, v in state.items() if not k.endswith('position_ids')}
            if name.startswith('openai'):
                cfg = CLIPConfig.from_dict(config);cfg._attn_implementation = 'eager'
                cfg.vision_config._attn_implementation = cfg.text_config._attn_implementation = 'eager'
                hf = CLIPModel(cfg).float().eval();hf.load_state_dict(state, strict=True)
                reference = build_model(clip_state(state, config)).float().eval()
                with torch.inference_mode():
                    image = compare(hf.get_image_features(pixel_values=fixture), reference.encode_image(fixture), 'CLIP image')
                    tokens = torch.zeros(2,77,dtype=torch.long);tokens[:,0]=49406;tokens[:,1:9]=torch.randint(2,1000,(2,8));tokens[:,9]=49407
                    text = compare(hf.get_text_features(input_ids=tokens), reference.encode_text(tokens), 'CLIP text')
                result['models'][name] = {'revision': item['revision'], 'image': image, 'text': text}
            else:
                cfg = ViTConfig.from_dict(config);cfg._attn_implementation = 'eager'
                # The converted HF config uses 1e-12. The pinned official DINO
                # architecture uses 1e-6; use the official equation deliberately.
                cfg.layer_norm_eps=1e-6
                hf = ViTModel(cfg, add_pooling_layer=False).float().eval()
                modern=any(k.startswith('layers.')for k in hf.state_dict())
                hf.load_state_dict(current_hf_dino_state(state,config,modern), strict=True)
                reference = vit_small(patch_size=16).float().eval();reference.load_state_dict(dino_state(state, config), strict=True)
                with torch.inference_mode(): image = compare(hf(pixel_values=fixture).last_hidden_state[:,0], reference(fixture), 'DINO CLS')
                result['models'][name] = {'revision': item['revision'], 'image': image,
                    'converted_config_layer_norm_eps':config['layer_norm_eps'],
                    'official_layer_norm_eps':cfg.layer_norm_eps,'modern_hf_key_mapping':modern}
            print(json.dumps({'reference_validated': name, 'result': result['models'][name]}), flush=True)
            del hf, reference, state;save()
        result.update(status='passed', finished=time.time(), benchmark_scoring_started=False);save()
    except Exception as exc:
        result.update(status='failed', error_type=type(exc).__name__, error=str(exc)[:600], finished=time.time());save();raise


if __name__ == '__main__': main()
