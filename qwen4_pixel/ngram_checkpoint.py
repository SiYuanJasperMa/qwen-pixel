"""CPU row loading and tensor-fragment export; no full-model checkpoint marker."""
import json
from pathlib import Path
import re


def inspect_layout(root, parameter_name, expected_shape, *, expected_model_id=None,
                   expected_revision=None, index_name='model.safetensors.index.json'):
    from safetensors import safe_open
    root = Path(root).resolve()
    complete = None
    if expected_model_id is not None or expected_revision is not None:
        if not expected_model_id or not expected_revision:
            raise ValueError('Bind both model ID and revision before reading real weights')
        complete = json.loads((root / 'model_snapshot_complete.json').read_text())
        if (complete['model_id'] != expected_model_id or complete['revision'] != expected_revision
                or complete['weight_shards'] != 33 or len(complete['weight_files_sha256']) != 33):
            raise ValueError('Pinned complete model receipt differs')
    index = json.loads((root / index_name).read_text())
    prefix = parameter_name.removesuffix('.weight')
    parts = []
    for key, filename in index['weight_map'].items():
        match = re.fullmatch(re.escape(prefix) + r'\.shard_(\d+)\.weight', key)
        if not match:
            continue
        file = (root / filename).resolve()
        if not file.is_relative_to(root):
            raise ValueError('Checkpoint index escapes the bound model directory')
        if complete is not None and filename not in complete['weight_files_sha256']:
            raise ValueError('N-gram piece is not covered by the completion receipt')
        with safe_open(str(file), framework='pt', device='cpu') as stream:
            value = stream.get_slice(key)
            shape, dtype = list(value.get_shape()), value.get_dtype()
        parts.append({'index': int(match[1]), 'key': key, 'file': str(file),
                      'shape': shape, 'dtype': dtype})
    parts.sort(key=lambda value: value['index'])
    if not parts or [p['index'] for p in parts] != list(range(len(parts))):
        raise ValueError('Missing or duplicate n-gram piece index')
    if complete is not None and len(parts) != 128:
        raise ValueError('Pinned Qwen4 table must have 128 serialized pieces')
    if len({(tuple(p['shape'][1:]), p['dtype']) for p in parts}) != 1:
        raise ValueError('N-gram piece dimensions or dtypes differ')
    offset = 0
    for part in parts:
        part['row_start'], part['row_end'] = offset, offset + part['shape'][0]
        offset = part['row_end']
    shape = [offset, *parts[0]['shape'][1:]]
    if shape != list(expected_shape) or len(shape) != 2:
        raise ValueError('Logical n-gram shape differs from the bound native shape')
    return {'parameter_name': parameter_name, 'shape': shape,
            'dtype': parts[0]['dtype'], 'parts': parts,
            'complete_model_receipt_verified': complete is not None}


def load_rows(layout, start, end):
    import torch
    from safetensors import safe_open
    if not 0 <= start <= end <= layout['shape'][0]:
        raise IndexError('Requested rows exceed the bound logical tensor')
    dtype = {'BF16': torch.bfloat16, 'F64': torch.float64,
             'F32': torch.float32, 'F16': torch.float16}[layout['dtype']]
    result = torch.empty((end - start, layout['shape'][1]), dtype=dtype)
    covered = 0
    for part in layout['parts']:
        low, high = max(start, part['row_start']), min(end, part['row_end'])
        if low >= high:
            continue
        with safe_open(part['file'], framework='pt', device='cpu') as stream:
            value = stream.get_slice(part['key'])[low - part['row_start']:high - part['row_start']]
            result[low - start:high - start].copy_(value)
            covered += high - low
    if covered != end - start:
        raise ValueError('The serialized pieces did not cover every requested row')
    return result


def export_fragment(weight, root, parameter_name, pieces=128, file_bytes=4 * 1024 ** 3,
                    prohibited_source_root=None):
    """Return a fragment index for later merging into a full checkpoint index."""
    from safetensors.torch import save_file
    from qwen4_pixel.io import sha, write
    root = Path(root).resolve()
    if not str(root).startswith('/mnt/bn/'):
        raise ValueError('Tensor fragments must use cloud storage')
    if prohibited_source_root is not None and root.is_relative_to(Path(prohibited_source_root).resolve()):
        raise ValueError('Never write into the original model snapshot')
    if (weight.device.type != 'cpu' or weight.ndim != 2 or not weight.is_floating_point()
            or not 1 <= pieces <= weight.shape[0] or file_bytes < 1):
        raise ValueError('Provide a real CPU tensor and valid fragment settings')
    index_file = root / 'ngram.safetensors.index.json'
    if index_file.exists() or list(root.glob('ngram-fragment-*.safetensors')):
        raise ValueError('Fragment output already exists; preserve prior evidence')
    root.mkdir(parents=True, exist_ok=True)
    prefix = parameter_name.removesuffix('.weight')
    base, extra = divmod(weight.shape[0], pieces)
    current, used, mapping, hashes, file_number = {}, 0, {}, {}, 0
    def flush(values):
        nonlocal file_number
        file_number += 1
        name = f'ngram-fragment-{file_number:05d}.safetensors'
        save_file(values, str(root / name))
        hashes[name] = sha(root / name)
        mapping.update({key: name for key in values})
    start = 0
    for index in range(pieces):
        count = base + int(index < extra)
        size = count * weight.shape[1] * weight.element_size()
        if current and used + size > file_bytes:
            flush(current)
            current, used = {}, 0
        value = weight[start:start + count].detach().contiguous().clone()
        start += count
        current[f'{prefix}.shard_{index}.weight'] = value
        used += size
    if current:
        flush(current)
    result = {'metadata': {'fragment_only': True, 'full_model_checkpoint': False,
                          'logical_shape': list(weight.shape), 'parameter_name': parameter_name,
                          'total_size': weight.numel() * weight.element_size()},
              'weight_map': mapping, 'files_sha256': hashes}
    write(index_file, result)
    return result
