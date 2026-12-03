"""Bind full RL to the user-selected one-epoch model and actual SFT stop."""
import hashlib
import json
from pathlib import Path
import time


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_bounded_diagnostic_handoff(project, diagnostic):
    diagnostic = Path(diagnostic)
    receipt = read(diagnostic / 'activation_receipt.json')
    summary = read(diagnostic / 'summary.json')
    lifecycle_path = diagnostic.with_suffix('.json')
    lifecycle = read(lifecycle_path)
    count = summary.get('groups_complete')
    if not (receipt.get('status') == 'stopped_after_sufficient_reward_groups'
            and receipt.get('original_schedule_completed') is False
            and type(count) is int and 6 <= count < 16
            and summary.get('groups_scheduled') == 16
            and summary.get('optimizer_updates') == 0
            and summary.get('groups_with_nonzero_variance', 0) > 0
            and receipt.get('groups_complete') == count
            and receipt.get('usable_groups') == summary['groups_with_nonzero_variance']
            and receipt.get('pending_groups_excluded') == summary.get('pending_groups')
            and receipt.get('all_diagnostic_processes_stopped') is True
            and lifecycle.get('status') == 'failed'
            and lifecycle.get('exit_code') == receipt.get('raw_worker_exit_code') == -15
            and receipt.get('raw_lifecycle_sha256') == sha(lifecycle_path)
            and receipt.get('summary_sha256') == sha(diagnostic / 'summary.json')
            and receipt.get('model_ready_sha256') == sha(diagnostic / 'model_ready.json')):
        raise ValueError('Bounded diagnostic handoff lacks matching direct evidence')
    expected = {f'group-{i:02d}/group.json' for i in range(count)}
    expected |= {f'group-{i:02d}/sample-{j:02d}/outcome.json'
                 for i in range(count) for j in range(8)}
    hashes = receipt.get('completed_files_sha256', {})
    if set(hashes) != expected:
        raise ValueError('Bounded diagnostic outcome inventory differs')
    for name in expected:
        if sha(diagnostic / name) != hashes[name]:
            raise ValueError('Completed diagnostic evidence changed')
    return {'kind': 'bounded_training_reward_handoff', 'groups_complete': count,
            'pending_groups_excluded': summary['pending_groups'],
            'usable_groups': summary['groups_with_nonzero_variance'],
            'receipt_sha256': sha(diagnostic / 'activation_receipt.json')}


def wait_for_diagnostic(project, diagnostic, timeout=21600):
    """Permit a submitted trainer to wait; never bypass completed outcome gates."""
    project, diagnostic = Path(project), Path(diagnostic)
    deadline = time.monotonic() + timeout
    print(json.dumps({'stage': 'waiting_reward_diagnostic', 'diagnostic': str(diagnostic),
                      'optimizer_updates': 0}), flush=True)
    while True:
        policy = read(project / 'TRAINING_POLICY.json')
        if policy.get('allow_rl') is not True or policy.get('rl_requested') is not True:
            raise ValueError('RL authorization withdrawn while waiting for diagnostic')
        if (diagnostic / 'activation_receipt.json').exists():
            verify_bounded_diagnostic_handoff(project, diagnostic)
            return
        lifecycle_path = diagnostic.with_suffix('.json')
        if lifecycle_path.exists() and read(lifecycle_path).get('status') == 'failed':
            raise ValueError('Reward diagnostic failed; inspect its preserved log')
        done_path, summary_path = diagnostic / 'worker_exit.json', diagnostic / 'summary.json'
        if done_path.exists():
            done = read(done_path)
            summary = read(summary_path)
            if not (done.get('exit_code') == 0 and summary.get('groups_complete') == 16
                    and summary.get('groups_with_nonzero_variance', 0) > 0):
                raise ValueError('Completed diagnostic has no fully graded nonzero learning signal')
            return
        if time.monotonic() >= deadline:
            raise TimeoutError('Diagnostic wait expired; never manufacture completed evidence')
        time.sleep(min(5., max(0., deadline - time.monotonic())))


def selected_source_gate(project, model, evaluation):
    project, model, evaluation = map(lambda p: Path(p).resolve(), (project, model, evaluation))
    base = project / 'benchmarks/five_suite_20261128'
    runs = base / 'runs'
    policy = read(project / 'TRAINING_POLICY.json')
    if not (policy.get('rl_requested') is True and policy.get('allow_rl') is True
            and policy.get('allow_continued_sft') is False
            and policy.get('rl_source_step') == 2515):
        raise ValueError('Current policy does not authorize RL from the selected SFT1 model')
    expected = runs / 'full_sft27_native_fsdp8_v2/train/checkpoint-2515'
    if model != expected.resolve() or policy.get('rl_source_model') != str(model):
        raise ValueError('Wrong selected full-model SFT1 source')
    marker = read(model / 'checkpoint_complete.json')
    identity = read(model / 'training_identity.json')
    index = read(model / 'model.safetensors.index.json')
    data_sha = policy.get('comparison_data_sha256')
    if not (marker.get('step') == identity.get('step') == 2515
            and marker.get('dataset_passes') == identity.get('dataset_passes') == 1.
            and marker.get('full_model') is True and marker.get('includes_vision') is True
            and identity.get('all_parameters_trainable') is True
            and identity.get('initialized_from_adapter') is False
            and identity.get('trainable_parameters') == 27356728560
            and identity.get('dataset_rows') == 20120 and identity.get('world_size') == 8
            and identity.get('data_sha256') == data_sha
            and index.get('metadata', {}).get('total_size') == 54713457120):
        raise ValueError('Selected full checkpoint identity is incomplete or mismatched')
    files = set(index.get('weight_map', {}).values())
    if len(files) != 13:
        raise ValueError('Incomplete selected full-model shard inventory')
    for name in files:
        shard = model / name
        if shard.parent.resolve() != model or not shard.is_file() or shard.stat().st_size <= 0:
            raise ValueError('Invalid selected full-model shard')
    stop_path = Path(policy['full_sft_immediate_stop_receipt'])
    stop = read(stop_path)
    run_name = stop.get('run_name')
    if run_name != 'full_sft27_native_fsdp8_v2_to3ep':
        raise ValueError('Stop receipt belongs to another continuation')
    lifecycle_path = runs / (run_name + '.json')
    lifecycle = read(lifecycle_path)
    latest_path = runs / run_name / 'train/metrics.jsonl'
    latest = json.loads(latest_path.read_text().splitlines()[-1])
    bound = stop.get('selected_checkpoint', {})
    if not (stop.get('status') == 'stopped_immediately_by_user'
            and stop.get('intentional_user_stop') is True
            and stop.get('all_training_processes_stopped') is True
            and stop.get('old_stop_controller_stopped') is True
            and stop.get('selected_model_step') == 2515
            and stop.get('selected_model_epoch') == 1.
            and stop.get('selected_model') == str(model)
            and lifecycle.get('status') not in ('running', 'starting')
            and lifecycle.get('exit_code') is not None
            and lifecycle.get('exit_code') == stop.get('raw_training_exit_code')
            and lifecycle.get('status') == stop.get('raw_training_lifecycle_status')
            and sha(lifecycle_path) == stop.get('raw_lifecycle_sha256')
            and latest.get('step') == stop.get('actual_last_logged_step')
            and bound.get('marker_sha256') == sha(model / 'checkpoint_complete.json')
            and bound.get('identity_sha256') == sha(model / 'training_identity.json')
            and bound.get('index_sha256') == sha(model / 'model.safetensors.index.json')):
        raise ValueError('Immediate user stop evidence does not match the selected model')
    val = read(evaluation)
    source = read(evaluation.parent / 'checkpoint_source.json')
    if not (val.get('step') == 2515 and val.get('scheduled') == val.get('completed') == 200
            and val.get('final_comparison_ready') is True
            and val.get('tasks_sha256') == sha(base / 'inputs/editval200_v1/tasks.jsonl')
            and val.get('training_data_sha256') == data_sha
            and source.get('checkpoint') == str(model) and source.get('step') == 2515):
        raise ValueError('Complete selected one-epoch validation evidence is missing')
    return {'stop': {'verified': True, 'selected_model_step': 2515,
                     'selected_model_epoch': 1., 'actual_last_logged_step': latest['step'],
                     'raw_training_exit_code': lifecycle['exit_code'],
                     'receipt_sha256': sha(stop_path)},
            'evaluation_receipt_sha256': sha(evaluation),
            'model_identity_sha256': sha(model / 'training_identity.json')}
