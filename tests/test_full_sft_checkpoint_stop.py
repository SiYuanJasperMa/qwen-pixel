import importlib.util
import json
from pathlib import Path
import pytest

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('boundary_stop', REPO / 'scripts/stop_full_sft_at_checkpoint.py')
stop = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stop)


def test_only_matching_training_output_belongs_to_controller():
    args = ['python', '/code/train.py', '--output', '/run/ours', '--data', '/data/train']
    assert stop.belongs_to_training(args, '/code/train.py', '/run/ours')
    assert not stop.belongs_to_training(args, '/code/train.py', '/run/someone_else')
    assert not stop.belongs_to_training(args, '/code/other.py', '/run/ours')
    assert not stop.belongs_to_training(['python', '/code/train.py', '--output'], '/code/train.py', '/run/ours')


def complete_checkpoint(tmp_path):
    names = [f'model-{i:05d}-of-00013.safetensors' for i in range(1, 14)]
    for name in names:
        (tmp_path / name).write_bytes(b'weight')
    marker = {'step': 5030, 'full_model': True, 'includes_vision': True,
              'resumable_training_state': False}
    identity = {'step': 5030, 'data_sha256': 'frozen', 'world_size': 8,
                'dataset_rows': 20120, 'optimized_sample_occurrences': 40240,
                'export_dtype': 'bfloat16', 'all_parameters_trainable': True, 'initialized_from_adapter': False, 'weight_files_sha256': {n: 'a' * 64 for n in names}}
    index = {'metadata': {'total_size': 100}, 'weight_map': {f'tensor{i}': n for i, n in enumerate(names)}}
    for name, obj in [('checkpoint_complete.json', marker), ('training_identity.json', identity),
                      ('model.safetensors.index.json', index)]:
        (tmp_path / name).write_text(json.dumps(obj))
    return identity


def test_complete_two_epoch_weights_are_valid_without_optimizer_state(tmp_path):
    complete_checkpoint(tmp_path)
    result = stop.validate_checkpoint(tmp_path, 5030, 'frozen', 100)
    assert result['weight_shards'] == 13
    assert result['dataset_passes'] == 2
    assert result['resumable_training_state'] is False


@pytest.mark.parametrize('mutation', ['missing_shard', 'wrong_step', 'wrong_data', 'wrong_bytes'])
def test_bad_or_mismatched_checkpoint_fails_closed(tmp_path, mutation):
    complete_checkpoint(tmp_path)
    step, data, size = 5030, 'frozen', 100
    if mutation == 'missing_shard':
        next(tmp_path.glob('*.safetensors')).unlink()
    elif mutation == 'wrong_step':
        step = 5031
    elif mutation == 'wrong_data':
        data = 'wrong'
    else:
        size = 101
    with pytest.raises(ValueError):
        stop.validate_checkpoint(tmp_path, step, data, size)


def test_last_metric_reads_the_final_record(tmp_path):
    p = tmp_path / 'metrics.jsonl'
    p.write_text(''.join(json.dumps({'step': i, 'loss': .3}) + '\n' for i in range(1, 100)))
    assert stop.last_metric(p)['step'] == 99
