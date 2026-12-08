import importlib.util
import math
from pathlib import Path
import pytest

ROOT=Path(__file__).resolve().parents[1]


def load(name, path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


protocol=load('grpo_protocol',ROOT/'rl/full_grpo_protocol.py')
prepare=load('grpo_tasks',ROOT/'rl/prepare_full_grpo_tasks.py')


def judge(**changes):
    result={k:5 for k in protocol.DIMENSIONS}
    result['target_extent_complete']=True
    result.update(changes)
    return result


def test_unknown_execution_and_judge_stay_pending():
    assert protocol.outcome_reward({'status':'unknown'})['reward'] is None
    assert protocol.outcome_reward({'status':'passed','output':'image.png'})['reward'] is None
    assert protocol.outcome_reward({'status':'failed'})['reward'] is None
    assert protocol.outcome_reward({'status':'passed','output':None},judge())['reward'] is None
    assert protocol.outcome_reward({'status':'failed'},format_pass=False,confirmed_failure=True)['reward']==0


def test_observed_opencv_dtype_error_is_program_failure_but_allocation_stays_unknown():
    error='Traceback (most recent call last):\n cv2.error: OpenCV: Unsupported format or combination of formats'
    assert protocol.confirmed_program_failure({'status':'failed','error':error})
    assert not protocol.confirmed_program_failure({'status':'failed','error':'cv2.error: Failed to allocate memory'})


def test_numpy_axis_error_resolves_pending_program_failure_without_reexecuting():
    execution = {'status': 'failed', 'output': None, '_known_failure': False,
                 'error': 'numpy.exceptions.AxisError: axis 1 is out of bounds for array of dimension 1'}
    previous = {'status': 'execution_pending', 'reward': None}
    assert protocol.reclassified_pending_failure(previous, execution)
    value = protocol.outcome_reward(execution, format_pass=True,
        confirmed_failure=protocol.confirmed_program_failure(execution))
    assert value['reward'] == pytest.approx(.05)
    assert value['strict_pass'] is False
    assert execution['_known_failure'] is False
    assert not protocol.reclassified_pending_failure({'status': 'judged', 'reward': 1.}, execution)
    execution['error'] = 'OSError: No space left on device'
    assert not protocol.reclassified_pending_failure(previous, execution)


def test_observed_unbound_local_error_does_not_discard_a_resolved_rollout_group():
    execution = {'status': 'failed', 'output': None, 'error':
        'run.py, line 53, in shape\n    d.line(coords, fill=255)\n'
        "UnboundLocalError: cannot access local variable 'coords' where it is not associated with a value"}
    value = protocol.outcome_reward(execution, format_pass=True,
        confirmed_failure=protocol.confirmed_program_failure(execution))
    known = protocol.outcome_reward({'status': 'failed', 'error': 'TypeError: bad mask'},
        format_pass=True, confirmed_failure=True)
    syntax = protocol.outcome_reward({'status': 'parse_error'},
        format_pass=False, confirmed_failure=True)
    stats = protocol.group_statistics([known] * 6 + [value, syntax])
    assert value['status'] == 'known_execution_failure'
    assert value['reward'] == pytest.approx(.05)
    assert value['strict_pass'] is False
    assert stats['eligible'] and stats['reward_mean'] == pytest.approx(.04375)


def test_observed_truncated_opencv_color_error_keeps_resolved_quality_rewards():
    execution = {'status': 'failed', 'output': None, 'error':
        'run.py, line 56, in paint\n    cv2.fillConvexPoly(flag, points, color)\n'
        "cv2.error: OpenCV(5.0.0) :-1: error: (-5:Bad argument) in function 'fillConvexPoly'\n"
        "> Scalar value for argument 'color' is not numeric"}
    value = protocol.outcome_reward(execution, format_pass=True,
        confirmed_failure=protocol.confirmed_program_failure(execution))
    observed = [.1, .2890625, .05, .17734375, .05, None, .05, .965625]
    outcomes = [{'reward': reward} for reward in observed]
    outcomes[5] = value
    assert value['status'] == 'known_execution_failure'
    assert value['reward'] == pytest.approx(.05)
    assert protocol.group_statistics(outcomes)['eligible']


def test_raw_pass_with_quality_three_is_not_strict_success():
    raw=judge(visual_quality=3, **{'pass':True})
    value=protocol.outcome_reward({'status':'passed','output':'image.png'},raw)
    assert value['strict_pass'] is False
    assert 0 < value['reward'] < 1
    assert raw['pass'] is True and raw['visual_quality']==3


def test_instruction_gate_and_noop_prevent_easy_quality_reward():
    execution={'status':'passed','output':'image.png'}
    assert protocol.outcome_reward(execution,judge(instruction_adherence=1))['reward']==.1
    assert protocol.outcome_reward(execution,judge(),no_op=True)['reward']==0
    assert protocol.outcome_reward(execution,judge())['reward']==1


def test_format_reward_is_small_and_execution_failure_has_no_effect_reward():
    value=protocol.outcome_reward({'status':'failed'},format_pass=True,confirmed_failure=True)
    assert value['reward']==.05 and value['components']['effect_reward']==0
    pending=protocol.outcome_reward({'status':'passed','output':'image.png'},format_pass=True)
    assert pending['reward'] is None and pending['components']['format_reward']==.05


def test_strict_pass_reward_exceeds_all_nonpassing_quality_rewards():
    execution={'status':'passed','output':'image.png'}
    strict=protocol.outcome_reward(execution,judge(**{k:4 for k in protocol.DIMENSIONS}))
    partial=protocol.outcome_reward(execution,judge(target_extent_complete=False))
    assert strict['strict_pass'] and strict['reward'] > partial['reward']


@pytest.mark.parametrize('value',[None,True,math.nan,6,0])
def test_invalid_dimension_is_pending(value):
    result=protocol.outcome_reward({'status':'passed','output':'image.png'},judge(visual_quality=value))
    assert result['reward'] is None


def test_group_with_pending_or_equal_rewards_has_no_update():
    assert not protocol.group_statistics([{'reward':0}]*8)['eligible']
    stats=protocol.group_statistics([{'reward':0}]*7+[{'reward':None}])
    assert stats['reason']=='pending_outcomes' and stats['reward_std'] is None
    stats=protocol.group_statistics([{'reward':v/7} for v in range(8)])
    assert stats['eligible'] and abs(sum(stats['advantages']))<1e-10


def test_probability_contract_rejects_stale_policy_and_wrong_temperature():
    task={'id':'t','source_sha256':'a'*64}
    r={'task_id':'t','source_sha256':'a'*64,'policy_version':0,
       'prompt_token_ids':[1,2],'sampling':dict(protocol.SAMPLING),
       'token_ids':[3,4],'sampled_logprobs':[-.5,-1.]}
    assert protocol.validate_rollout_identity(r,task,0,[1,2])==2
    with pytest.raises(ValueError): protocol.validate_rollout_identity(r,task,1,[1,2])
    r['sampling']['temperature']=1
    with pytest.raises(ValueError): protocol.validate_rollout_identity(r,task,0,[1,2])


def test_only_training_rft_prompts_export_without_answers():
    r={'id':'t','image':'source.png','answer':'secret teacher answer','target':'target.png',
       'meta':{'split':'train','mode':'rft','final_qualified':True,'dataset':'source',
               'original_instruction':'edit','source_rgb_sha256':'a'*64,
               'source_sha256':'b'*64,'task_id':'t'}}
    task=prepare.task_from_row(r)
    assert 'answer' not in task and 'target' not in task
    r['meta']['mode']='ti'; assert prepare.task_from_row(r) is None
    r['meta']['mode']='rft'; r['meta']['split']='validation'
    assert prepare.task_from_row(r) is None


@pytest.mark.parametrize('code',['x=1','def edit(): return 1',
                               'def edit(image, target): return image',
                               'async def edit(image): return image'])
def test_format_reward_requires_complete_expected_edit_interface(code):
    with pytest.raises(ValueError): protocol.validate_edit_program({'executable_code':code})


def test_program_interface_validation_does_not_execute_code():
    code='raise RuntimeError("must not execute")\ndef edit(image): return image'
    assert protocol.validate_edit_program({'executable_code':code})==code


def test_disk_or_unknown_runtime_errors_are_not_program_zero_rewards():
    for error in ['OSError: Disk quota exceeded','No space left on device',"No module named 'cv2'",'']:
        execution={'status':'failed','error':error}
        assert not protocol.confirmed_program_failure(execution)
        assert protocol.outcome_reward(execution,format_pass=True,
            confirmed_failure=protocol.confirmed_program_failure(execution))['reward'] is None
    assert protocol.confirmed_program_failure({'status':'failed','error':'TypeError: wrong image type'})


def test_diagnostic_is_balanced_unique_source_and_deterministic():
    tasks=[{'id':str(i),'dataset':'a' if i%2 else 'b','source_rgb_sha256':str(i)} for i in range(40)]
    a=prepare.balanced_diagnostic(tasks);b=prepare.balanced_diagnostic(list(reversed(tasks)))
    assert a==b and len(a)==16 and len({t['source_rgb_sha256'] for t in a})==16
    assert sum(t['dataset']=='a' for t in a)==8


def test_reward_telemetry_does_not_replace_unknown_component_means_with_zero():
    failure=protocol.outcome_reward({'status':'failed'},format_pass=True,confirmed_failure=True)
    unknown=protocol.outcome_reward({'status':'unknown'},format_pass=True)
    value=protocol.reward_telemetry([failure]*7+[unknown])
    assert value['pending_samples']==1
    assert value['mean_format_reward']==pytest.approx(.05)
    assert value['mean_execution_reward'] is None and value['mean_effect_reward'] is None
    assert value['valid_output_count']==0
