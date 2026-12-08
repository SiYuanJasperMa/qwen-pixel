import pytest
from benchmark_radar.agentic_core import (feedback_prompt, parse_action, update_artifact,
                                         paired_metrics, candidate_identity, MODEL, source_only_helpers)


def test_feedback_contains_only_source_program_and_executor_not_judge_or_target():
    task = {'instruction': 'Change the label to {new}', 'target': 'SECRET_TARGET',
            'judge': {'reason': 'SECRET_ORACLE', 'image_pass': True}}
    prompt = feedback_prompt(task, 'def edit(image):\n    x={"color": 4}\n    return image',
                             {'status': 'failed', 'error': 'AxisError: axis 1 invalid'}, True, 1)
    rendered = prompt.format(instruction='unused')
    assert '{new}' in rendered and '{"color": 4}' in rendered
    assert 'SECRET_TARGET' not in rendered and 'SECRET_ORACLE' not in rendered
    assert 'AxisError' in rendered and 'ORIGINAL source' in rendered


def test_finish_and_refine_actions_accept_complete_json_only():
    assert parse_action('```json\n{"decision":"finish","reason":"keep it"}\n```')['decision'] == 'finish'
    assert parse_action('{"executable_code":"def edit(image): return image"}')['decision'] == 'refine'
    with pytest.raises(ValueError):
        parse_action('{"decision":"refine"}')
    with pytest.raises(ValueError):
        parse_action('{"decision":"finish"')


def test_failed_transaction_keeps_last_valid_artifact_without_score_selection():
    old = {'image': 'old.png', 'code': 'old'}
    assert update_artifact(old, 'new', {'status': 'failed', 'output': None}) is old
    assert update_artifact(old, 'new', {'status': 'passed', 'output': 'new.png'})['image'] == 'new.png'
    assert update_artifact(None, 'new', {'status': 'failed', 'output': None}) is None


def test_paired_test_counts_regressions_and_uses_unique_case_pairs():
    value = paired_metrics([(False, True)] * 7 + [(True, False)] + [(True, True)] * 2)
    assert value['gained'] == 7 and value['lost'] == 1
    assert value['delta_pp'] == 60
    assert value['exact_mcnemar_p'] == pytest.approx(18 / 256)


def test_initializer_rejects_different_model_or_case():
    task = {'id': 'x', 'instruction': 'edit', 'source_sha256': 'a'}
    record = {**task, 'model': MODEL}
    score = {**record, 'status': 'judged'}
    candidate_identity(task, record, score)
    with pytest.raises(ValueError):
        candidate_identity(task, {**record, 'model': 'GPT-6.2-Sol'}, score)


def test_execution_helpers_cannot_read_targets_or_write_outside_the_execution():
    source_only_helpers('def edit(image):\n    return load_image("input.png")')
    with pytest.raises(ValueError):
        source_only_helpers('def edit(image):\n    return load_image("/private/target.png")')
    with pytest.raises(ValueError):
        source_only_helpers('def edit(image):\n    save_image(image, "/outside/source.png")\n    return image')


def test_radar_extra_root_requires_identical_cases_and_keeps_pending_axis_open(tmp_path):
    import json
    from benchmark_radar.sft_radar import build
    base, extra = tmp_path / 'base', tmp_path / 'extra'
    task = {'id': 'a', 'benchmark': 'suite', 'instruction': 'edit', 'source_sha256': 'sha'}
    for root in (base, extra):
        (root / 'inputs').mkdir(parents=True)
        (root / 'inputs/tasks.jsonl').write_text(json.dumps(task) + '\n')
    plan = {'root': str(base), 'benchmarks': ['suite'], 'models': [], 'name': 'test', 'protocol_id': 'single'}
    extras = [{'name': 'agentic', 'root': str(extra)}]
    assert build(plan, extras)['cells']['suite']['agentic']['strict_success_rate'] is None
    (extra / 'scores/agentic').mkdir(parents=True)
    (extra / 'scores/agentic/a.json').write_text(json.dumps({**task, 'model': 'agentic', 'status': 'judged', 'image_pass': True}))
    assert build(plan, extras)['cells']['suite']['agentic']['strict_success_rate'] == 1
    (extra / 'inputs/tasks.jsonl').write_text(json.dumps({**task, 'instruction': 'different'}) + '\n')
    with pytest.raises(ValueError, match='identical fixed case'):
        build(plan, extras)


def test_unavailable_last_response_keeps_known_artifact_without_adding_a_call():
    from benchmark_radar.budget_recovery import valid_budget_fallback
    pending = {'status': 'service_pending'}
    call = {'logical_call': 3}
    execution = {'status': 'passed', 'output': 'actual_edited.png'}
    assert valid_budget_fallback(pending, call, execution, final_reply_available=False) == 'actual_edited.png'
    with pytest.raises(ValueError):
        valid_budget_fallback(pending, {'logical_call': 2}, execution, final_reply_available=False)
    with pytest.raises(ValueError):
        valid_budget_fallback(pending, call, {'status': 'unknown', 'output': None}, final_reply_available=False)
    with pytest.raises(ValueError):
        valid_budget_fallback(pending, call, execution, final_reply_available=True)
