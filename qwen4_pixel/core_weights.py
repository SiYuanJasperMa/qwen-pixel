"""Load native core weights while leaving the owned n-gram rows untouched."""
import json
from pathlib import Path


def core_spec(serialized_spec, ngram_parameter):
    prefix = ngram_parameter.removesuffix('.weight') + '.shard_'
    result = {name: entry for name, entry in serialized_spec.items()
              if not name.startswith(prefix) and name != ngram_parameter}
    if not result or result == serialized_spec:
        raise ValueError('Bind the native serialized n-gram table pieces')
    return result


def assign_core_state(model, values, excluded_parameter):
    import torch
    state = model.state_dict()
    expected = set(state) - {excluded_parameter}
    if excluded_parameter not in state or set(values) != expected:
        raise ValueError('Require every native core parameter and persistent buffer exactly once')
    owner = model.get_parameter(excluded_parameter)
    for name, value in values.items():
        target = state[name]
        if not target.is_meta or value.device.type != 'cpu' or value.shape != target.shape:
            raise ValueError('Bind matching real CPU tensors to fresh meta core state: ' + name)
        if value.is_floating_point() != target.is_floating_point():
            raise ValueError('Core parameter/buffer dtype category differs: ' + name)
        if not value.is_floating_point() and value.dtype != target.dtype:
            raise ValueError('Persistent integer buffer dtype differs: ' + name)
    staged = {name: value.to(dtype=torch.float32 if value.is_floating_point() else value.dtype,
                             device='cpu', copy=True)
              for name, value in values.items()}
    result = model.load_state_dict(staged, strict=False, assign=True)
    if result.missing_keys != [excluded_parameter] or result.unexpected_keys:
        raise ValueError('Unexpected state after native core assignment')
    if model.get_parameter(excluded_parameter) is not owner:
        raise ValueError('Core loading replaced the owned n-gram parameter')
    return {'core_saved_keys': len(staged), 'owned_rows_preserved': True,
            'core_parameter_storage_dtype': 'float32', 'integer_buffers_preserved': True}


def load_native_core(model, source, expected_spec, ngram_parameter, model_id, revision):
    from safetensors import safe_open
    source = Path(source).resolve()
    receipt = json.loads((source / 'model_snapshot_complete.json').read_text())
    if (receipt['model_id'] != model_id or receipt['revision'] != revision
            or receipt['weight_shards'] != 33 or len(receipt['weight_files_sha256']) != 33):
        raise ValueError('Complete pinned model receipt is required before weight loading')
    mapping = json.loads((source / 'model.safetensors.index.json').read_text())['weight_map']
    expected = core_spec(expected_spec, ngram_parameter)
    state = model.state_dict()
    if set(expected) != set(state) - {ngram_parameter}:
        raise ValueError('Native core schema does not match the fresh model')
    values = {}
    for filename in sorted({mapping[name] for name in expected}):
        path = (source / filename).resolve()
        if not path.is_relative_to(source) or filename not in receipt['weight_files_sha256']:
            raise ValueError('Core file escapes the pinned complete snapshot')
        with safe_open(str(path), framework='pt', device='cpu') as stream:
            for name in sorted(name for name in expected if mapping[name] == filename):
                entry, view = expected[name], stream.get_slice(name)
                if list(view.get_shape()) != entry['shape'] or view.get_dtype() != entry['dtype']:
                    raise ValueError('Pinned core weight shape or dtype changed: ' + name)
                values[name] = stream.get_tensor(name)
    result = assign_core_state(model, values, ngram_parameter)
    return {**result, 'pinned_model_id': model_id, 'pinned_revision': revision,
            'core_files': len({mapping[name] for name in expected}),
            'original_table_payload_loaded_by_core': False}
