import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from qwen4_pixel.adapter_scope import adapter_scope
from qwen4_pixel import main_workflow as flow


def test_waiting_evaluation_never_calls_gpu_or_launch():
    plan = {'run': 'lora_r128_e2', 'training_job': ['job', 'trial', 'pod']}
    with patch.object(flow, 'baseline_ready', return_value=(False, {'baseline': {'resolved': 499}})), \
            patch.object(flow, 'gpu_ready') as gpu, patch.object(flow, 'launch_training') as launch:
        assert flow.advance(plan, '/not-used', True)['state'] == 'waiting_for_baseline_evaluation'
        gpu.assert_not_called()
        launch.assert_not_called()


def test_only_one_complete_baseline_is_not_enough(tmp_path, monkeypatch):
    monkeypatch.setattr(flow, 'RADAR', tmp_path)
    tasks = [dict(id=str(i), source_sha256='source', instruction='edit') for i in range(500)]
    (tmp_path / 'inputs').mkdir()
    file = tmp_path / 'inputs/tasks.jsonl'
    file.write_text(''.join(json.dumps(t)+'\n' for t in tasks))
    for name in ['a', 'b']:
        d = tmp_path / 'generation' / name
        d.mkdir(parents=True)
        (d / 'generation_exit.json').write_text(json.dumps(dict(exit_code=0, scheduled=500)))
        d = tmp_path / 'scores' / name
        d.mkdir(parents=True)
        for t in tasks[:500 if name == 'a' else 499]:
            (d / (t['id'] + '.json')).write_text(json.dumps(dict(t, model=name, status='method_failure')))
    ready, progress = flow.baseline_ready({'baseline_models': ['a', 'b'], 'benchmark_tasks_sha256': flow.sha(file)})
    assert not ready and progress['a']['ready'] and progress['b']['resolved'] == 499


def fake_model(base_trainable=False, rank=128):
    names = ['language.lora_A.weight', 'visual.lora_A.weight', 'visual.merger.lora_A.weight']
    params = [(n, SimpleNamespace(requires_grad=True, numel=lambda: 100)) for n in names]
    params.append(('base.weight', SimpleNamespace(requires_grad=base_trainable, numel=lambda: 1000)))
    return SimpleNamespace(peft_config={'default': SimpleNamespace(r=rank, lora_alpha=256)},
                           named_parameters=lambda: iter(params))


def test_adapter_scope_accepts_all_three_groups():
    result = adapter_scope(fake_model(), 128, 256)
    assert result['trainable_parameter_elements'] == 300
    assert result['trainable_groups'] == dict(language=100, vision=100, aligner=100)


@pytest.mark.parametrize('model', [fake_model(base_trainable=True), fake_model(rank=64)])
def test_adapter_scope_rejects_changed_base_or_rank(model):
    with pytest.raises(ValueError):
        adapter_scope(model, 128, 256)
