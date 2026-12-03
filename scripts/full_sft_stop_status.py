"""Read-only validation of a user-requested full-SFT stop for public status."""
import hashlib
import json
from pathlib import Path


def verified_stop(folder, run_name, pointer, policy, lifecycle, latest):
    path = Path(folder) / 'user_stop_receipt.json'
    if not path.exists():
        return {'verified': False, 'reason': 'receipt_not_present'}
    try:
        receipt = json.loads(path.read_text())
        if receipt.get('status') == 'stopped_immediately_by_user':
            checkpoint = Path(receipt['selected_model'])
            bound = receipt['selected_checkpoint']
            if not (policy.get('allow_continued_sft') is False
                    and policy.get('rl_source_step') == 2515
                    and receipt.get('run_name') == run_name
                    and receipt.get('intentional_user_stop') is True
                    and receipt.get('all_training_processes_stopped') is True
                    and receipt.get('old_stop_controller_stopped') is True
                    and receipt.get('selected_model_step') == 2515
                    and receipt.get('selected_model_epoch') == 1.
                    and lifecycle.get('status') not in ('running', 'starting')
                    and lifecycle.get('exit_code') == receipt.get('raw_training_exit_code')
                    and lifecycle.get('status') == receipt.get('raw_training_lifecycle_status')
                    and latest.get('step') == receipt.get('actual_last_logged_step')):
                raise ValueError('immediate_stop_identity_mismatch')
            for name, key in [('checkpoint_complete.json', 'marker_sha256'),
                              ('training_identity.json', 'identity_sha256'),
                              ('model.safetensors.index.json', 'index_sha256')]:
                if hashlib.sha256((checkpoint / name).read_bytes()).hexdigest() != bound.get(key):
                    raise ValueError('selected_checkpoint_hash_mismatch')
            return {'verified': True, 'reason': 'immediate_user_stop_selected_sft1',
                    'selected_model_step': 2515, 'selected_model_epoch': 1.,
                    'actual_last_logged_step': latest['step'],
                    'raw_training_lifecycle_status': lifecycle['status'],
                    'raw_training_exit_code': lifecycle['exit_code'],
                    'receipt_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                    'metadata_verified': True, 'full_weight_bytes_rehashed': False}
        target = pointer.get('target_steps')
        if not (type(target) is int and target == 5030
                and policy.get('full_sft_planned_epochs') == 2
                and receipt.get('run_name') == run_name
                and receipt.get('status') == 'stopped_at_complete_checkpoint'
                and receipt.get('intentional_user_stop') is True
                and receipt.get('all_training_processes_stopped') is True
                and receipt.get('requested_epochs') == 2
                and receipt.get('selected_model_step') == target
                and receipt.get('selected_model_epoch') == 2.):
            raise ValueError('stop_receipt_identity_mismatch')
        if (lifecycle.get('status') in ('running', 'starting')
                or lifecycle.get('exit_code') is None
                or lifecycle.get('exit_code') != receipt.get('raw_training_exit_code')
                or lifecycle.get('status') != receipt.get('raw_training_lifecycle_status')):
            raise ValueError('raw_lifecycle_not_closed_or_mismatched')
        last = receipt.get('actual_last_logged_step')
        if not (type(last) is int and last >= target and latest.get('step') == last
                and receipt.get('unretained_extra_updates') == last - target):
            raise ValueError('last_step_mismatch')
        checkpoint = Path(folder) / f'checkpoint-{target}'
        marker = json.loads((checkpoint / 'checkpoint_complete.json').read_text())
        identity = json.loads((checkpoint / 'training_identity.json').read_text())
        index = json.loads((checkpoint / 'model.safetensors.index.json').read_text())
        sha = policy.get('comparison_data_sha256')
        if not (sha and identity.get('data_sha256') == sha
                and identity.get('step') == marker.get('step') == target
                and identity.get('world_size') == 8 and identity.get('dataset_rows') == 20120
                and identity.get('optimized_sample_occurrences') == target * 8
                and identity.get('all_parameters_trainable') is True
                and identity.get('initialized_from_adapter') is False
                and identity.get('export_dtype') == 'bfloat16'
                and marker.get('full_model') is True and marker.get('includes_vision') is True
                and index.get('metadata', {}).get('total_size') == 54713457120):
            raise ValueError('complete_checkpoint_identity_mismatch')
        files = set(index.get('weight_map', {}).values())
        hashes = identity.get('weight_files_sha256', {})
        if len(files) != 13 or set(hashes) != files:
            raise ValueError('incomplete_weight_shards')
        for name in files:
            shard = checkpoint / name
            if (shard.parent.resolve() != checkpoint.resolve()
                    or not name.endswith('.safetensors') or not shard.is_file()
                    or shard.stat().st_size <= 0 or len(hashes[name]) != 64):
                raise ValueError('invalid_weight_shard')
        bound = receipt.get('checkpoint', {})
        if bound.get('step') != target or bound.get('data_sha256') != sha:
            raise ValueError('receipt_checkpoint_mismatch')
        for name, key in [('checkpoint_complete.json', 'marker_sha256'),
                          ('training_identity.json', 'identity_sha256'),
                          ('model.safetensors.index.json', 'index_sha256')]:
            digest = hashlib.sha256((checkpoint / name).read_bytes()).hexdigest()
            if bound.get(key) != digest:
                raise ValueError('receipt_checkpoint_hash_mismatch')
        return {'verified': True, 'reason': 'receipt_and_complete_checkpoint_match',
                'selected_model_step': target, 'selected_model_epoch': 2.,
                'actual_last_logged_step': last, 'unretained_extra_updates': last - target,
                'raw_training_lifecycle_status': lifecycle['status'],
                'raw_training_exit_code': lifecycle['exit_code'],
                'optimizer_state_saved': marker.get('resumable_training_state') is True,
                'receipt_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                'metadata_verified': True, 'full_weight_bytes_rehashed': False}
    except (OSError, ValueError, TypeError, KeyError):
        return {'verified': False, 'reason': 'receipt_or_checkpoint_verification_failed'}
