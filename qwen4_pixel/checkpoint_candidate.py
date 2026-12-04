"""Validate checkpoint part coverage before writing a candidate index.

This helper never writes a checkpoint completion marker. Coverage and payload
integrity do not prove training progress or a usable complete Qwen4 checkpoint.
"""
import hashlib
import json
import math
from pathlib import Path
import struct

from qwen4_pixel.io import sha, write


DTYPE_BYTES = {'BF16': 2, 'F16': 2, 'F32': 4, 'F64': 8,
               'I64': 8, 'I32': 4, 'I16': 2, 'I8': 1, 'U8': 1, 'BOOL': 1}


def serialized_spec(native_state, logical_checkpoint, ngram_parameter, pieces=128):
    """Expand full saved state, including persistent buffers, into file layout."""
    if (ngram_parameter not in native_state or not ngram_parameter.endswith('.ngram_embedding.weight')
            or not isinstance(pieces, int) or isinstance(pieces, bool) or pieces < 1):
        raise ValueError('Bind a global native table and a valid serialization count')
    container = ngram_parameter.removesuffix('.ngram_embedding.weight')
    buffers = [container + '.' + name for name in
               ('layer_multipliers', 'ngram_heads_vocab_sizes', 'ngram_heads_offsets')]
    if any(name not in native_state for name in buffers):
        raise ValueError('Full saved state must include native n-gram persistent buffers')
    if any(logical_checkpoint.get(name, {}).get('dtype') != 'I64' for name in buffers):
        raise ValueError('Native n-gram persistent buffers must preserve int64 dtype')
    result = {}
    for name, value in native_state.items():
        native_shape = list(value['shape'])
        source = logical_checkpoint.get(name)
        if source is None or source['shape'] != native_shape or source['dtype'] not in DTYPE_BYTES:
            raise ValueError('Native global shape is not covered by checkpoint: ' + name)
        if name != ngram_parameter:
            result[name] = {'shape': native_shape, 'dtype': source['dtype']}
            continue
        if len(native_shape) != 2 or not 1 <= pieces <= native_shape[0]:
            raise ValueError('Expected the global two-dimensional table')
        base, extra = divmod(native_shape[0], pieces)
        prefix = name.removesuffix('.weight')
        for index in range(pieces):
            result[f'{prefix}.shard_{index}.weight'] = {
                'shape': [base + int(index < extra), native_shape[1]], 'dtype': source['dtype']}
    return result


def _bound(root, relative):
    if not isinstance(relative, str) or Path(relative).is_absolute():
        raise ValueError('Checkpoint file names must be relative to the bound output')
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError('Missing file or path escapes the bound output: ' + relative)
    return path


def _header(path):
    with path.open('rb') as stream:
        raw = stream.read(8)
        if len(raw) != 8:
            raise ValueError('Incomplete safetensors prefix')
        size = struct.unpack('<Q', raw)[0]
        if not 0 < size <= 64 * 1024 ** 2:
            raise ValueError('Invalid safetensors header size')
        raw = stream.read(size)
        if len(raw) != size:
            raise ValueError('Incomplete safetensors header')
    header = json.loads(raw)
    return {key: value for key, value in header.items() if key != '__metadata__'}, size + 8


def validate_parts(root, manifests, expected_spec):
    """Read file hashes and headers, without materializing checkpoint tensors."""
    root = Path(root).resolve()
    if not str(root).startswith('/mnt/bn/') or not expected_spec or not manifests:
        raise ValueError('Bind a cloud output and a nonempty complete expected schema')
    mapping, hashes, parts = {}, {}, []
    for relative in manifests:
        manifest = json.loads(_bound(root, relative).read_text())
        current, current_hashes = manifest['weight_map'], manifest['files_sha256']
        if not current or set(current.values()) != set(current_hashes):
            raise ValueError('Every part file must have exactly one hash receipt')
        if set(current) & set(mapping):
            raise ValueError('Duplicate tensor key across checkpoint parts')
        for name, digest in current_hashes.items():
            _bound(root, name)
            if name in hashes and hashes[name] != digest:
                raise ValueError('Conflicting hash receipts')
            hashes[name] = digest
        mapping.update(current)
        parts.append(manifest)
    if set(mapping) != set(expected_spec):
        raise ValueError('Checkpoint tensor coverage differs: missing=' +
                         str(sorted(set(expected_spec) - set(mapping))) + ' extra=' +
                         str(sorted(set(mapping) - set(expected_spec))))
    total = 0
    for filename, digest in hashes.items():
        path = _bound(root, filename)
        if sha(path) != digest:
            raise ValueError('Checkpoint payload hash differs: ' + filename)
        header, payload_start = _header(path)
        expected_keys = {name for name, file in mapping.items() if file == filename}
        if set(header) != expected_keys:
            raise ValueError('Unindexed or missing tensor in part file: ' + filename)
        intervals = []
        for name, entry in header.items():
            spec = expected_spec[name]
            if entry['shape'] != spec['shape'] or entry['dtype'] != spec['dtype']:
                raise ValueError('Tensor shape or dtype differs: ' + name)
            width = math.prod(spec['shape']) * DTYPE_BYTES[spec['dtype']]
            low, high = entry['data_offsets']
            if low < 0 or high - low != width:
                raise ValueError('Tensor payload byte extent differs: ' + name)
            intervals.append((low, high))
            total += width
        end = 0
        for low, high in sorted(intervals):
            if low != end:
                raise ValueError('Tensor payload intervals overlap or have gaps')
            end = high
        if payload_start + end != path.stat().st_size:
            raise ValueError('Checkpoint payload length differs from its header')
    for part in parts:
        expected_size = sum(math.prod(expected_spec[name]['shape']) *
                            DTYPE_BYTES[expected_spec[name]['dtype']] for name in part['weight_map'])
        declared = part['metadata']['total_size']
        if isinstance(declared, bool) or not isinstance(declared, int) or declared != expected_size:
            raise ValueError('Part total_size differs from its tensors')
    return {'weight_map': mapping, 'files_sha256': hashes, 'total_size': total,
            'tensor_count': len(mapping), 'coverage_complete': True,
            'expected_spec_sha256': hashlib.sha256(json.dumps(expected_spec, sort_keys=True).encode()).hexdigest(),
            'full_model_checkpoint_export_verified': False}


def assemble_candidate(root, manifests, expected_spec, name='model.index.candidate.json'):
    root = Path(root).resolve()
    if not name.endswith('.candidate.json') or Path(name).name != name:
        raise ValueError('Only a candidate index name is allowed')
    destination = root / name
    if destination.exists():
        raise ValueError('Preserve any prior candidate index')
    result = validate_parts(root, manifests, expected_spec)
    write(destination, {'metadata': {'total_size': result['total_size'],
                                    'candidate_only': True, 'full_model_checkpoint': False},
                        'weight_map': result['weight_map']})
    return {**result, 'candidate_index': name, 'candidate_sha256': sha(destination)}
