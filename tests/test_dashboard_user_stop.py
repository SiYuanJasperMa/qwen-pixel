import hashlib
import importlib.util
import json
from pathlib import Path

MODULE = Path(__file__).resolve().parents[1] / 'scripts/full_sft_stop_status.py'
spec = importlib.util.spec_from_file_location('stop_status', MODULE)
status = importlib.util.module_from_spec(spec)
spec.loader.exec_module(status)


def write(path, value):
    path.write_text(json.dumps(value))


def fixture(tmp_path):
    folder = tmp_path / 'train'
    cp = folder / 'checkpoint-5030'
    cp.mkdir(parents=True)
    names = [f'model-{i:05d}-of-00013.safetensors' for i in range(1, 14)]
    for name in names:
        (cp / name).write_bytes(b'weight_fixture')
    identity = {'data_sha256': 'a'*64, 'step': 5030, 'world_size': 8,
        'dataset_rows': 20120, 'optimized_sample_occurrences': 40240,
        'all_parameters_trainable': True, 'initialized_from_adapter': False,
        'export_dtype': 'bfloat16', 'weight_files_sha256': {n: 'b'*64 for n in names}}
    write(cp / 'training_identity.json', identity)
    write(cp / 'checkpoint_complete.json', {'step': 5030, 'full_model': True,
        'includes_vision': True, 'resumable_training_state': False})
    write(cp / 'model.safetensors.index.json', {'metadata': {'total_size': 54713457120},
        'weight_map': {str(i): n for i, n in enumerate(names)}})
    bound = {'step': 5030, 'data_sha256': 'a'*64}
    for name, key in [('checkpoint_complete.json', 'marker_sha256'),
                      ('training_identity.json', 'identity_sha256'),
                      ('model.safetensors.index.json', 'index_sha256')]:
        bound[key] = hashlib.sha256((cp / name).read_bytes()).hexdigest()
    receipt = {'run_name': 'owned', 'status': 'stopped_at_complete_checkpoint',
        'intentional_user_stop': True, 'all_training_processes_stopped': True,
        'requested_epochs': 2, 'selected_model_step': 5030, 'selected_model_epoch': 2.,
        'actual_last_logged_step': 5031, 'unretained_extra_updates': 1,
        'raw_training_exit_code': -15, 'raw_training_lifecycle_status': 'failed',
        'checkpoint': bound}
    write(folder / 'user_stop_receipt.json', receipt)
    args = [folder, 'owned', {'target_steps': 5030},
            {'full_sft_planned_epochs': 2, 'comparison_data_sha256': 'a'*64},
            {'status': 'failed', 'exit_code': -15}, {'step': 5031}]
    return args, receipt, cp


def test_complete_requested_stop_preserves_nonzero_exit_and_extra_steps(tmp_path):
    args, _, _ = fixture(tmp_path)
    result = status.verified_stop(*args)
    assert result['verified']
    assert result['raw_training_exit_code'] == -15
    assert result['actual_last_logged_step'] == 5031
    assert result['unretained_extra_updates'] == 1
    assert result['optimizer_state_saved'] is False
    assert result['full_weight_bytes_rehashed'] is False
    assert str(tmp_path) not in json.dumps(result)


def test_without_receipt_failure_is_not_intentional_stop(tmp_path):
    args, _, _ = fixture(tmp_path)
    (args[0] / 'user_stop_receipt.json').unlink()
    assert not status.verified_stop(*args)['verified']


def test_missing_shard_blocks_stop_display(tmp_path):
    args, _, cp = fixture(tmp_path)
    next(cp.glob('*.safetensors')).unlink()
    assert not status.verified_stop(*args)['verified']


def test_tampered_checkpoint_metadata_blocks_stop_display(tmp_path):
    args, _, cp = fixture(tmp_path)
    with (cp / 'training_identity.json').open('a') as f:
        f.write(' ')
    assert not status.verified_stop(*args)['verified']


def test_running_process_or_changed_exit_blocks_stop_display(tmp_path):
    args, _, _ = fixture(tmp_path)
    args[4] = {'status': 'running'}
    assert not status.verified_stop(*args)['verified']
    args[4] = {'status': 'failed', 'exit_code': 1}
    assert not status.verified_stop(*args)['verified']


def test_last_step_and_target_must_match(tmp_path):
    args, _, _ = fixture(tmp_path)
    args[5] = {'step': 5032}
    assert not status.verified_stop(*args)['verified']
    args[5] = {'step': 5031}
    args[2] = {'target_steps': 7545}
    assert not status.verified_stop(*args)['verified']


def test_other_run_receipt_is_rejected(tmp_path):
    args, receipt, _ = fixture(tmp_path)
    receipt['run_name'] = 'other'
    write(args[0] / 'user_stop_receipt.json', receipt)
    assert not status.verified_stop(*args)['verified']
