import importlib.util
import json
from pathlib import Path
import sys
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
sys.path.insert(0,str(ROOT/'benchmarks/five_suite_20261128'))
from score_current_checkpoints import current_models


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))


def make_source(base,name,run,method,step,full=True):
    cp=base/'runs'/run/'train'/('checkpoint-'+str(step))
    marker={'full_model':full,'includes_vision':full,'step':step,'optimizer_updates':step,'method':method}
    write(cp/'checkpoint_complete.json',marker)
    write(cp/'training_identity.json',{'all_parameters_trainable':full,'initialized_from_adapter':not full,
        'trainable_parameters':27356728560 if full else 100})
    folder=base/'runs/editval200_v1'/name
    write(folder/'checkpoint_source.json',{'checkpoint':str(cp),'method':method,'step':step,'optimizer_updates':step})
    return folder


def test_current_sft_and_true_full_rl_are_selected_but_legacy_lora_is_not(tmp_path):
    write(tmp_path/'runs/current_full_sft27_training.json',{'run_name':'current_sft'})
    write(tmp_path/'runs/FULL_RL27_PHASE_PLAN_20261203.json',{'run_name':'current_rl'})
    make_source(tmp_path,'SFT-current','current_sft','full_parameter_sft',3773)
    make_source(tmp_path,'SFT-old','old','full_parameter_sft',2515)
    make_source(tmp_path,'RL-current','current_rl','full_parameter_grpo',25)
    make_source(tmp_path,'RL-lora','current_rl','full_parameter_grpo',50,full=False)
    assert current_models(tmp_path)==['RL-current','SFT-current']


def test_mismatched_source_update_is_not_selected(tmp_path):
    write(tmp_path/'runs/current_full_sft27_training.json',{'run_name':'current_sft'})
    write(tmp_path/'runs/FULL_RL27_PHASE_PLAN_20261203.json',{'run_name':'current_rl'})
    folder=make_source(tmp_path,'RL-current','current_rl','full_parameter_grpo',25)
    source=json.loads((folder/'checkpoint_source.json').read_text());source['optimizer_updates']=50
    write(folder/'checkpoint_source.json',source)
    assert current_models(tmp_path)==[]


def test_verified_complete_models_are_not_scored_again(tmp_path):
    write(tmp_path/'runs/current_full_sft27_training.json',{'run_name':'current_sft'})
    write(tmp_path/'runs/FULL_RL27_PHASE_PLAN_20261203.json',{'run_name':'current_rl'})
    folder=make_source(tmp_path,'SFT-current','current_sft','full_parameter_sft',3773)
    write(folder/'verified_final_evaluation.json',{'final_comparison_ready':True,'completed':200})
    assert current_models(tmp_path)==[]


def test_incomplete_or_adapter_checkpoint_never_enters_rl_generation(tmp_path):
    path=ROOT/'rl/watch_full_rl_vllm.py'
    spec=importlib.util.spec_from_file_location('rl_watch',path)
    watcher=importlib.util.module_from_spec(spec);spec.loader.exec_module(watcher)
    write(tmp_path/'checkpoint_complete.json',{'full_model':False,'includes_vision':False,'optimizer_updates':25})
    with pytest.raises(ValueError):watcher.validate_checkpoint(tmp_path,25,'source')
