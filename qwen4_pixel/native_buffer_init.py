"""Initialize generated rotary buffers before native meta/FSDP materialization.

These four nonpersistent buffers are absent from the checkpoint. A generic
to_empty() cannot generate their numerical values. This helper materializes
only the native weight-free rotary modules, preserving model parameters and
the three persistent n-gram buffers. It does not load or execute Qwen4.
"""
import torch


def initialize_meta_rotary_buffers(model):
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        Qwen4MoeTextRotaryEmbedding, Qwen4MoeVisionRotaryEmbedding)
    allowed = {Qwen4MoeTextRotaryEmbedding, Qwen4MoeVisionRotaryEmbedding}
    staged, records = [], []
    for path, module in model.named_modules():
        names = sorted(module._non_persistent_buffers_set)
        if not names:
            continue
        if type(module) not in allowed or set(names) != {'inv_freq', 'original_inv_freq'}:
            raise ValueError('Unknown generated buffer owner; explicit initialization required: ' + path)
        if any(True for _ in module.parameters()):
            raise ValueError('Only native weight-free rotary modules may be materialized')
        with torch.device('cpu'):
            fresh = type(module)(module.config)
        for name in names:
            before, value = module._buffers[name], fresh._buffers[name]
            if before is None or not before.is_meta:
                raise ValueError('Initialize only fresh meta rotary buffers, before device materialization')
            if before.shape != value.shape or value.dtype != torch.float32:
                raise ValueError('Native generated buffer shape or FP32 dtype differs: ' + path + '.' + name)
            if value.device.type != 'cpu' or not torch.isfinite(value).all():
                raise ValueError('Native rotary constructor did not produce finite CPU values')
            staged.append((module, name, value.detach().clone()))
            records.append({'name': path + '.' + name, 'shape': list(value.shape),
                            'dtype': 'float32', 'device': 'cpu', 'persistent': False})
    if not records:
        raise ValueError('No native generated rotary buffers were found')
    # Reject unknown modules or malformed buffers before changing any module.
    for module, name, value in staged:
        module.register_buffer(name, value, persistent=False)
    return {'initialized_buffers': records, 'parameters_materialized': False,
            'persistent_buffers_modified': False,
            'required_fsdp_buffer_dtype': 'float32 or preserve existing dtype',
            'full_model_loaded': False, 'model_forward_calls': 0}
