"""Reconstruct checkpoint-free rotary buffers and restore persistent source buffers."""
import json
from pathlib import Path


def restore_rotary(model, allowed):
    import torch
    records = []
    for path, module in model.named_modules():
        if type(module) not in allowed:
            continue
        with torch.device('cpu'):
            fresh = type(module)(module.config)
        for name in ('inv_freq', 'original_inv_freq'):
            old, expected = module._buffers[name], fresh._buffers[name]
            device = old.device if not old.is_meta else next(model.parameters()).device
            same = not old.is_meta and old.dtype == torch.float32 and torch.equal(old.cpu(), expected)
            records.append({'name': path + '.' + name, 'persistent': False,
                            'before_dtype': str(old.dtype), 'before_matches_source': same})
            module.register_buffer(name, expected.to(device=device, dtype=torch.float32), persistent=False)
    return records


def restore(model, plan):
    import torch
    from safetensors import safe_open
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        Qwen4MoeTextRotaryEmbedding, Qwen4MoeVisionRotaryEmbedding)
    from qwen4_pixel.rl_model_audit import source_key
    records = restore_rotary(model, {Qwen4MoeTextRotaryEmbedding, Qwen4MoeVisionRotaryEmbedding})
    modules = dict(model.named_modules())
    root = Path(plan['model'])
    index = json.loads((root / 'model.safetensors.index.json').read_text())['weight_map']
    for name, buffer in model.named_buffers():
        key = source_key(name).removeprefix('base_model.model.')
        if key not in index:
            continue
        with safe_open(str(root / index[key]), framework='pt', device='cpu') as source:
            expected = source.get_tensor(key)
        if expected.numel() > 1_000_000:
            raise ValueError('Unexpected large persistent buffer')
        same = not buffer.is_meta and buffer.dtype == expected.dtype and torch.equal(buffer.cpu(), expected)
        records.append({'name': name, 'persistent': True, 'before_dtype': str(buffer.dtype),
                        'before_matches_source': same})
        parent, attribute = name.rsplit('.', 1)
        device = buffer.device if not buffer.is_meta else next(model.parameters()).device
        modules[parent].register_buffer(attribute, expected.to(device=device), persistent=True)
    return {'source_step': plan['source_step'], 'records': records,
            'corrected_buffers': sum(not r['before_matches_source'] for r in records),
            'model_parameters_modified': False}
