import json

from qwen4_pixel.rl_status import collect


def setup_run(tmp_path):
    output = tmp_path / 'train'
    queue = tmp_path / 'queue'
    output.mkdir()
    (queue / 'requests').mkdir(parents=True)
    (queue / 'responses').mkdir()
    plan = tmp_path / 'plan.json'
    plan.write_text(json.dumps({'output': str(output), 'queue': str(queue),
                               'run_name': 'test', 'source_step': 4500,
                               'reward_weights': {}}))
    life = tmp_path / 'life.json'
    life.write_text(json.dumps({'status': 'running'}))
    (tmp_path / 'active_workflow.json').write_text(json.dumps({
        'rl_plan': str(plan), 'rl_training_lifecycle': str(life)}))
    for rank in range(8):
        (output / f'model_ready_rank{rank}.json').write_text('{}')
    return output, queue


def test_ready_and_pending_are_not_an_update(tmp_path):
    output, queue = setup_run(tmp_path)
    for key in ('known', 'waiting', 'unclaimed'):
        (queue / 'requests' / f'{key}.json').write_text('{}')
    (queue / 'responses/known.json').write_text('{"reward": 0.25}')
    (queue / 'responses/waiting.json').write_text('{"reward": null}')
    result = collect(tmp_path)
    assert result['phase'] == 'sampling_or_reward'
    assert result['optimizer_steps'] is None
    assert not result['first_update_verified']
    assert result['completed_outcomes'] == 1
    assert result['pending_outcomes'] == 2
    assert result['known_reward_mean'] == 0.25


def test_first_update_proof_precedes_logging(tmp_path):
    output, _ = setup_run(tmp_path)
    (output / 'first_update.json').write_text(json.dumps({
        'optimizer_step': 1, 'policy_delta_l1': 0.5,
        'sampled_reference_unchanged': True}))
    result = collect(tmp_path)
    assert result['phase'] == 'updating_verified'
    assert result['optimizer_steps'] == 1


def test_partial_log_and_changed_reference_are_not_verified(tmp_path):
    output, _ = setup_run(tmp_path)
    (output / 'v0').mkdir()
    (output / 'v0/logging.jsonl').write_text(
        '{"global_step/max_steps": "1/100", "loss": 0.1}\n{"loss":')
    (output / 'first_update.json').write_text(json.dumps({
        'optimizer_step': 1, 'policy_delta_l1': 0.5,
        'sampled_reference_unchanged': False}))
    result = collect(tmp_path)
    assert result['optimizer_steps'] == 1
    assert not result['first_update_verified']
