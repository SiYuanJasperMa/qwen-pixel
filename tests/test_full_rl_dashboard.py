import importlib.util
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('rl_dashboard',ROOT/'scripts/full_rl_dashboard.py')
dashboard=importlib.util.module_from_spec(spec);spec.loader.exec_module(dashboard)


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))


def test_no_run_is_not_fabricated_as_started(tmp_path):
    value=dashboard.collect(tmp_path)
    assert value['started'] is False and value['observed_optimizer_updates']==0
    assert value['phase']=='waiting_reward_diagnostic'


def test_attempted_optimizer_step_without_canary_is_distinct(tmp_path):
    folder=tmp_path/'runs/full_rl27_native_fsdp8_v1/train'
    write(folder/'optimizer_events/first.json',{'optimizer_updates':1,'optimizer_step_applied':True})
    value=dashboard.collect(tmp_path)
    assert value['observed_optimizer_updates']==1 and value['started'] is False
    assert value['phase']=='canary_unverified'


def test_full_canary_and_eight_real_ready_identities_are_required(tmp_path):
    folder=tmp_path/'runs/full_rl27_native_fsdp8_v1/train'
    write(folder/'state.json',{'optimizer_updates':1})
    write(tmp_path/'runs/full_rl27_native_fsdp8_v1.json',{'status':'running'})
    write(folder/'gradient_check.json',{'nonzero_update':True,'includes_vision':True,
        'reference_unchanged':True,'all_parameters_trainable':True,'trainable_parameters':27356728560})
    identity={'method':'full_parameter_grpo','all_parameters_trainable':True,
        'initialized_from_adapter':False,'trainable_parameters':27356728560,'world_size':8}
    for rank in range(8):write(folder/f'model_ready_rank{rank}.json',identity)
    value=dashboard.collect(tmp_path)
    assert value['started'] is True and value['phase']=='training'
    write(folder/'model_ready_rank0.json',{})
    assert dashboard.collect(tmp_path)['started'] is False


def test_running_diagnostic_is_not_reported_as_optimizer_update(tmp_path):
    runs=tmp_path/'runs';runs.mkdir()
    (runs/'full_rl27_diagnostic_sft1_v1.json').write_text(json.dumps({'status':'running'}))
    value=dashboard.collect(tmp_path)
    assert value['phase']=='reward_diagnostic'
    assert value['started'] is False and value['observed_optimizer_updates']==0


def test_submitted_trainer_waiting_diagnostic_is_not_model_loading(tmp_path):
    runs=tmp_path/'runs';runs.mkdir()
    (runs/'full_rl27_native_fsdp8_v1.json').write_text(json.dumps({'status':'running'}))
    (runs/'full_rl27_diagnostic_sft1_v1.json').write_text(json.dumps({'status':'running'}))
    value=dashboard.collect(tmp_path)
    assert value['phase']=='reward_diagnostic'
    assert value['loaded_ranks']==0 and value['started'] is False


def test_bounded_handoff_does_not_label_loading_actor_as_failed(tmp_path):
    runs=tmp_path/'runs';runs.mkdir()
    (runs/'full_rl27_native_fsdp8_v1.json').write_text(json.dumps({'status':'running'}))
    (runs/'full_rl27_diagnostic_sft1_v1.json').write_text(json.dumps({'status':'failed','exit_code':-15}))
    d=runs/'full_rl27_diagnostic_sft1_v1';d.mkdir()
    (d/'activation_receipt.json').write_text(json.dumps({'status':'stopped_after_sufficient_reward_groups',
        'all_diagnostic_processes_stopped':True,'raw_worker_exit_code':-15}))
    value=dashboard.collect(tmp_path)
    assert value['phase']=='loading' and value['started'] is False
