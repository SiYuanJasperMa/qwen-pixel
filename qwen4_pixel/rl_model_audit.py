"""Compare sampled live FSDP policy/reference/base tensors to their source files."""
import json
import re
from pathlib import Path


def source_key(name):
    name = name.removeprefix('module.')
    for wrapper in ('_checkpoint_wrapped_module', '_fsdp_wrapped_module'):
        name = name.replace('.' + wrapper + '.', '.')
    return re.sub(r'\.(default|ref_adapter)\.weight$', '.weight', name)


def source_slice(parameter, tensor_slice, limit=128):
    """Read the live rank's first rows from a source tensor, including empty shards."""
    import torch
    local = parameter.to_local() if hasattr(parameter, 'to_local') else parameter
    placements = getattr(parameter, 'placements', ())
    if len(placements) > 1 or any(not p.is_shard() for p in placements):
        raise ValueError('Unexpected FSDP placements')
    if placements:
        dim = placements[0].dim
        if dim != 0:
            raise ValueError('Expected row sharding')
        mesh = parameter.device_mesh
        rank = mesh.get_local_rank()
        count = mesh.size()
        chunk = (parameter.shape[0] + count - 1) // count
        start = rank * chunk
    else:
        start = 0
    if not local.numel():
        return local.detach().float().cpu().flatten(), torch.empty(0)
    shape = tuple(parameter.shape)
    needed, tail = limit, []
    for size in reversed(shape[1:]):
        width = min(size, needed)
        tail.append(slice(0, width))
        needed = (needed + width - 1) // width
    rows = min(local.shape[0], needed)
    index = (slice(start, start + rows),) + tuple(reversed(tail))
    expected = tensor_slice[index].to(dtype=local.dtype).float().flatten()[:limit]
    actual = local.detach().flatten()[:limit].float().cpu()
    return actual, expected


def audit(model, plan):
    import torch
    from safetensors import safe_open
    parameters = dict(model.named_parameters())
    adapter = Path(plan['adapter']) / 'adapter_model.safetensors'
    names = [n for n in parameters if ('.lora_A.default.' in n or '.lora_B.default.' in n)]
    vision = [n for n in names if 'visual' in n]
    language = [n for n in names if 'visual' not in n]
    checks = []
    with safe_open(str(adapter), framework='pt', device='cpu') as source:
        for name in vision + language:
            for live_name in (name, name.replace('.default.', '.ref_adapter.')):
                if live_name not in parameters:
                    raise ValueError('Reference counterpart missing: ' + live_name)
                key = source_key(live_name)
                actual, expected = source_slice(parameters[live_name], source.get_slice(key))
                matched = torch.equal(actual, expected)
                checks.append({'name': live_name, 'source_key': key, 'elements': actual.numel(),
                               'matches_source': matched})
    base = Path(plan['model'])
    index = json.loads((base / 'model.safetensors.index.json').read_text())['weight_map']
    base_names, unmapped = [], []
    for name in parameters:
        if 'lora_' in name:
            continue
        key = source_key(name).removeprefix('base_model.model.').replace('.base_layer.', '.')
        if key in index:
            base_names.append(name)
        else:
            unmapped.append({'name': name, 'source_key': key})
    if not base_names or not language:
        raise ValueError('Base or policy tensor audit scope missing')
    for name in base_names:
        key = source_key(name).removeprefix('base_model.model.').replace('.base_layer.', '.')
        with safe_open(str(base / index[key]), framework='pt', device='cpu') as source:
            if parameters[name].ndim == 0:
                actual = parameters[name].detach().cpu().reshape(-1)
                expected = source.get_tensor(key).to(actual.dtype).reshape(-1)
            else:
                actual, expected = source_slice(parameters[name], source.get_slice(key))
        checks.append({'name': name, 'source_key': key, 'elements': actual.numel(),
                       'matches_source': torch.equal(actual, expected)})
    result = {'source_step': plan['source_step'], 'checks': checks, 'unmapped_base_parameters': unmapped,
              'all_sampled_tensors_match': all(c['matches_source'] for c in checks)}
    return result
