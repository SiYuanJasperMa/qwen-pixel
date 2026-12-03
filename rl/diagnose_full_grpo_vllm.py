"""Sample 16 training-only groups before RL; preserve every response and raw grade."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE/'scripts'))
sys.path.insert(0, str(CODE/'rl'))
sys.path.insert(0, str(CODE/'benchmarks/five_suite_20261128'))
from full_grpo_protocol import VERSION, SAMPLING, REWARD_WEIGHTS, outcome_reward, group_statistics, validate_rollout_identity, validate_edit_program, confirmed_program_failure


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n'); tmp.replace(path)


def rgb_digest(path):
    from PIL import Image
    with Image.open(path) as im:
        rgb=im.convert('RGB')
        return hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--project', type=Path, required=True)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--tasks', type=Path, required=True)
    p.add_argument('--tasks-sha256', required=True)
    p.add_argument('--validation-receipt', type=Path, required=True)
    p.add_argument('--critic-dir', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--gpu', required=True)
    p.add_argument('--runtime', type=Path, required=True)
    a=p.parse_args()
    for key,value in vars(a).items():
        if isinstance(value,Path):setattr(a,key,value.resolve())
    if a.out.exists(): raise ValueError('Fresh diagnostic output required; never replay unknown calls')
    policy=json.loads((a.project/'TRAINING_POLICY.json').read_text())
    if not (policy.get('rl_requested') is True and policy.get('full_sft_planned_epochs') == 2):
        raise ValueError('Current policy does not request two-epoch SFT then RL')
    marker=json.loads((a.model/'checkpoint_complete.json').read_text())
    identity=json.loads((a.model/'training_identity.json').read_text())
    validation=json.loads(a.validation_receipt.read_text())
    receipt=json.loads((a.model.parent/'user_stop_receipt.json').read_text())
    from full_sft_stop_status import verified_stop
    runs=a.project/'benchmarks/five_suite_20261128/runs'
    pointer=json.loads((runs/'current_full_sft27_training.json').read_text())
    lifecycle=json.loads((runs/(pointer['run_name']+'.json')).read_text())
    latest=json.loads((a.model.parent/'metrics.jsonl').read_text().splitlines()[-1])
    stop=verified_stop(a.model.parent,pointer['run_name'],pointer,policy,lifecycle,latest)
    validation_tasks=a.project/'benchmarks/five_suite_20261128/inputs/editval200_v1/tasks.jsonl'
    if not (marker.get('step') == identity.get('step') == receipt.get('selected_model_step') == 5030
            and marker.get('full_model') is True and marker.get('includes_vision') is True
            and identity.get('data_sha256') == policy.get('comparison_data_sha256')
            and receipt.get('all_training_processes_stopped') is True
            and receipt.get('status') == 'stopped_at_complete_checkpoint'
            and validation.get('step') == 5030 and validation.get('completed') == 200
            and validation.get('final_comparison_ready') is True
            and stop['verified'] is True
            and validation.get('tasks_sha256') == digest(validation_tasks)
            and validation.get('training_data_sha256') == policy.get('comparison_data_sha256')):
        raise ValueError('Two-epoch stop and complete validation gate has not closed')
    if digest(a.tasks) != a.tasks_sha256: raise ValueError('Diagnostic tasks changed')
    tasks=[json.loads(line) for line in a.tasks.read_text().splitlines()]
    if len(tasks)!=16 or len({t['id'] for t in tasks})!=16:
        raise ValueError('Expected exactly sixteen unique training-only tasks')
    if any(t.get('split')!='train' or t.get('construction_mode')!='rft'
           or t.get('no_target_input') is not True or 'answer' in t or 'target' in t for t in tasks):
        raise ValueError('Diagnostic input includes unauthorized supervision')
    os.environ['CUDA_VISIBLE_DEVICES']=a.gpu
    os.environ['QWEN_PIXEL_PROJECT']=str(a.project)
    from full_grpo_runtime import configure
    configure(a.runtime,short_ipc=True)
    from PIL import Image
    import torch
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams
    from pixel.oneshot_io import prompt_text
    from pixel.outcome_critic import queued_judge
    from api_probe import SYSTEM,PROMPT,parse_answer,audit,run_code
    a.out.mkdir(parents=True)
    processor=AutoProcessor.from_pretrained(a.model)
    processor.image_processor.size={'shortest_edge':262144,'longest_edge':262144}
    eos=processor.tokenizer.convert_tokens_to_ids('<|im_end|>')
    engine=LLM(model=str(a.model),dtype='bfloat16',max_model_len=16384,
        gpu_memory_utilization=.92,max_num_seqs=8,max_num_batched_tokens=4096,
        limit_mm_per_prompt={'image':1,'video':0},
        mm_processor_kwargs={'size':{'shortest_edge':262144,'longest_edge':262144}},
        generation_config='vllm',logprobs_mode='processed_logprobs',seed=42,
        enforce_eager=True,kernel_config={'enable_jit_warmup':False})
    sampling=SamplingParams(n=8,temperature=.8,top_p=1.,top_k=-1,
        repetition_penalty=1.,max_tokens=6144,logprobs=1,stop_token_ids=[eos],seed=42)
    policy_version='sft2-step5030:'+digest(a.model/'training_identity.json')
    save(a.out/'model_ready.json',{'policy_version':policy_version,'model':str(a.model),
        'training_tasks_sha256':a.tasks_sha256,'sampling':SAMPLING,'reward_weights':REWARD_WEIGHTS,'scope':'reward_diagnostic_only',
        'rl_optimizer_updates':0,'ready_at':time.time(),'script_sha256':digest(__file__)})
    groups=[]
    for i,task in enumerate(tasks):
        folder=a.out/f'group-{i:02d}'; folder.mkdir()
        if digest(task['image'])!=task['source_sha256']: raise ValueError('Training source changed')
        row={'id':task['id'],'image':task['image'],'system':SYSTEM,
             'instruction':PROMPT.format(instruction=task['instruction'])}
        text=prompt_text(processor,row)
        with Image.open(task['image']) as im: source=im.convert('RGB')
        native=processor(text=[text],images=[source],return_tensors='pt')
        prompt_ids=native['input_ids'][0].tolist()
        save(folder/'call_started.json',{'task_id':task['id'],'requested_completions':8,'started':time.time()})
        responses=engine.generate([{'prompt':text,'multi_modal_data':{'image':source}}],sampling,use_tqdm=False)
        response=responses[0]
        save(folder/'raw_responses.json',{'prompt_token_ids':response.prompt_token_ids,
            'outputs':[{'text':c.text,'token_ids':list(c.token_ids),'finish_reason':c.finish_reason,
                        'stop_reason':c.stop_reason,'sampled_logprobs':
                        [float(p[token].logprob) for token,p in zip(c.token_ids,c.logprobs)]
                        if c.logprobs is not None else None} for c in response.outputs]})
        if response.prompt_token_ids!=prompt_ids or len(response.outputs)!=8:
            raise ValueError('vLLM prompt serialization or group size differs from the declared contract')
        outcomes=[]
        def score(j_completion):
            j,completion=j_completion; sample=folder/f'sample-{j:02d}'; sample.mkdir()
            ids=list(completion.token_ids)
            if completion.logprobs is None: raise ValueError('Sampled probabilities missing')
            old=[float(p[token].logprob) for token,p in zip(ids,completion.logprobs)]
            rollout={'task_id':task['id'],'source_sha256':task['source_sha256'],
                'policy_version':policy_version,'prompt_token_ids':prompt_ids,'sampling':SAMPLING,
                'token_ids':ids,'sampled_logprobs':old,'finish_reason':completion.finish_reason,
                'stop_reason':completion.stop_reason}
            validate_rollout_identity(rollout,task,policy_version,prompt_ids)
            (sample/'completion.txt').write_text(completion.text)
            save(sample/'rollout.json',rollout)
            execution={}; raw_judge=None; failure=False; no_op=False; format_pass=False
            if completion.finish_reason=='length':
                execution={'status':'truncated','output':None}; failure=True
            else:
                try:
                    code=validate_edit_program(parse_answer(completion.text)); audit(code)
                    format_pass=True
                    (sample/'program.py').write_text(code)
                except (ValueError, SyntaxError, KeyError) as exc:
                    execution={'status':'parse_error','output':None,'error':str(exc)[:500]}; failure=True
                except Exception as exc:
                    execution={'status':'unknown','output':None,'error':type(exc).__name__+': '+str(exc)[:500]}
                if format_pass:
                    try:
                        execution=run_code(code,Path(task['image']),sample/'edited.png')
                        failure=confirmed_program_failure(execution)
                    except Exception as exc:
                        execution={'status':'unknown','output':None,'error':type(exc).__name__+': '+str(exc)[:500]}
            if execution.get('status')=='passed' and execution.get('output'):
                no_op=rgb_digest(execution['output'])==task['source_rgb_sha256']
                try:
                    result=queued_judge(a.critic_dir,task['image'],execution['output'],task['instruction'])
                    saved=json.loads((a.critic_dir/'responses'/(result['critic_key']+'.json')).read_text())
                    raw_judge=saved['judge']
                except Exception as exc:
                    execution['judge_error']=type(exc).__name__+': '+str(exc)[:500]
            reward=outcome_reward(execution,raw_judge,format_pass=format_pass,
                confirmed_failure=failure,no_op=no_op)
            save(sample/'outcome.json',{'execution':execution,'raw_judge':raw_judge,
                'raw_pass':raw_judge.get('pass') if raw_judge else None,'normalized_outcome':reward})
            return reward
        with ThreadPoolExecutor(max_workers=8) as pool:
            outcomes=list(pool.map(score,enumerate(response.outputs)))
        stats=group_statistics(outcomes)
        record={'group':i,'task_id':task['id'],'dataset':task['dataset'],**stats,'optimizer_updates':0,
                'format_passes':sum(o['components']['format_pass'] is True for o in outcomes),
                'valid_image_outputs':sum(o['components']['execution_reward']==.05 for o in outcomes),
                'strict_successes':sum(o['strict_pass'] is True for o in outcomes),
                'effect_rewards':[o['components']['effect_reward'] for o in outcomes],
                'format_rewards':[o['components']['format_reward'] for o in outcomes]}
        save(folder/'group.json',record); groups.append(record)
        save(a.out/'summary.json',{'protocol':VERSION,'groups_complete':len(groups),
            'groups_scheduled':16,'sampled_completions':8*len(groups),
            'groups_with_nonzero_variance':sum(g['eligible'] for g in groups),
            'pending_groups':sum(g['reason']=='pending_outcomes' for g in groups),
            'equal_reward_groups':sum(g['reason']=='equal_rewards' for g in groups),
            'groups':groups,'optimizer_updates':0,'rl_started':False,'updated':time.time()})
        print(json.dumps(record),flush=True); source.close()
    engine.llm_engine.engine_core.shutdown(timeout=30)
    save(a.out/'worker_exit.json',{'exit_code':0,'completed_groups':16,'optimizer_updates':0,'finished':time.time()})


if __name__=='__main__': main()
