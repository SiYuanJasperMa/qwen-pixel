"""Persistent, training-only vLLM worker and official NCCL weight update receiver."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode=True
CODE=Path(__file__).resolve().parents[1]
for p in [CODE,CODE/'scripts',CODE/'rl',CODE/'benchmarks/five_suite_20261128']:sys.path.insert(0,str(p))
from full_grpo_queue import ALLOWED,request_digest,write
from full_grpo_protocol import VERSION,SAMPLING,REWARD_WEIGHTS,validate_edit_program,outcome_reward,validate_rollout_identity,confirmed_program_failure
from full_grpo_runtime import configure


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rgb_sha(path):
    from PIL import Image
    with Image.open(path) as im:
        rgb=im.convert('RGB')
        return hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest()


def clear_updated_weight_caches(engine):
    engine.reset_prefix_cache()
    engine.reset_mm_cache()


def main():
    p=argparse.ArgumentParser()
    for name in ['project','model','queue','critic-dir','out','runtime','tasks','sft-evaluation','diagnostic']:
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--run-id',required=True);p.add_argument('--gpu',required=True)
    p.add_argument('--group-size',type=int,default=8);p.add_argument('--temperature',type=float,default=.8)
    p.add_argument('--max-new-tokens',type=int,default=6144)
    p.add_argument('--gpu-memory-utilization',type=float,default=.80)
    p.add_argument('--tensor-parallel',type=int,default=1)
    p.add_argument('--wait-diagnostic',action='store_true')
    a=p.parse_args()
    for key,value in vars(a).items():
        if isinstance(value,Path):setattr(a,key,value.resolve())
    if a.out.exists() or (a.queue/'model_ready.json').exists():raise ValueError('Fresh worker output and queue required')
    if (a.group_size,a.temperature,a.max_new_tokens,a.gpu_memory_utilization)!=(8,.8,6144,.80):
        raise ValueError('Worker group/sampling/memory budget differs from the frozen recipe')
    if a.tensor_parallel not in (1,2,4) or len(a.gpu.split(','))!=a.tensor_parallel:
        raise ValueError('Declared GPU list and rollout TP width disagree')
    from run_full_grpo_fsdp8 import activation_gate,verify_release
    if a.wait_diagnostic:
        from full_grpo_activation import wait_for_diagnostic
        configure(a.runtime)
        wait_for_diagnostic(a.project,a.diagnostic)
    gate=activation_gate(a);code_commit=verify_release()
    training_tasks={t['id']:t for t in map(json.loads,a.tasks.read_text().splitlines())}
    identity=json.loads((a.model/'training_identity.json').read_text())
    if identity.get('step')!=2515 or identity.get('all_parameters_trainable') is not True:
        raise ValueError('Rollout worker only accepts the complete selected full SFT1 model')
    configure(a.runtime,short_ipc=True);os.environ['CUDA_VISIBLE_DEVICES']=a.gpu
    os.environ['QWEN_PIXEL_PROJECT']=str(a.project)
    from PIL import Image
    from transformers import AutoProcessor
    from vllm import LLM,SamplingParams
    from pixel.oneshot_io import prompt_text
    from pixel.outcome_critic import queued_judge
    from api_probe import SYSTEM,PROMPT,parse_answer,audit,run_code
    a.out.mkdir(parents=True)
    processor=AutoProcessor.from_pretrained(a.model)
    processor.image_processor.size={'shortest_edge':262144,'longest_edge':262144}
    eos=processor.tokenizer.convert_tokens_to_ids('<|im_end|>')
    engine=LLM(model=str(a.model),dtype='bfloat16',max_model_len=16384,
        tensor_parallel_size=a.tensor_parallel,
        max_num_seqs=8,max_num_batched_tokens=4096,gpu_memory_utilization=.80,
        enforce_eager=True,logprobs_mode='processed_logprobs',generation_config='vllm',
        weight_transfer_config={'backend':'nccl'},
        limit_mm_per_prompt={'image':1,'video':0},
        mm_processor_kwargs={'size':{'shortest_edge':262144,'longest_edge':262144}},
        kernel_config={'enable_jit_warmup':False})
    write(a.queue/'model_ready.json',{'run_id':a.run_id,'model':str(a.model),'ready_at':time.time(),
        'sampling':SAMPLING,'reward_weights':REWARD_WEIGHTS,'gpu_memory_utilization':.8,
        'tensor_parallel_size':a.tensor_parallel,
        'scope':'training_only_full_rl_rollout','activation_gate':gate,
        'code_commit':code_commit,'script_sha256':sha(__file__),'rl_started':False})
    expected_names=set(json.loads((a.model/'model.safetensors.index.json').read_text())['weight_map'])
    expected_bytes=54713457120;version=-1;active_update=False;expected_sequence=1

    def sample_group(payload):
        task=payload['task'];group=payload['group']
        if payload['policy_version']!=version or active_update:raise ValueError('Rollout policy is stale or changing')
        if (training_tasks.get(task.get('id'))!=task
                or task.get('split')!='train' or task.get('construction_mode')!='rft'
                or task.get('no_target_input') is not True or 'answer' in task or 'target' in task
                or not Path(task['image']).resolve().is_relative_to(a.project)):
            raise ValueError('Only protected source-only training input is accepted')
        if sha(task['image'])!=task['source_sha256']:raise ValueError('Training source changed')
        folder=a.out/f'group-{group:04d}'
        if folder.exists():raise ValueError('An earlier rollout exists; do not replay it')
        folder.mkdir()
        row={'id':task['id'],'image':task['image'],'system':SYSTEM,
             'instruction':PROMPT.format(instruction=task['instruction'])}
        text=prompt_text(processor,row)
        with Image.open(task['image']) as im:source=im.convert('RGB')
        native=processor(text=[text],images=[source],return_tensors='pt')
        prompt_ids=native['input_ids'][0].tolist()
        params=[SamplingParams(temperature=.8,top_p=1.,top_k=-1,repetition_penalty=1.,
            max_tokens=6144,logprobs=1,stop_token_ids=[eos],seed=42+8*group+j) for j in range(8)]
        write(folder/'call_started.json',{'requested_completions':8,'policy_version':version,'started_at':time.time()})
        responses=engine.generate([{'prompt':text,'multi_modal_data':{'image':source}} for _ in range(8)],params,use_tqdm=False)
        raw=[{'prompt_token_ids':r.prompt_token_ids,'outputs':[{'text':c.text,'token_ids':list(c.token_ids),
            'finish_reason':c.finish_reason,'stop_reason':c.stop_reason,
            'sampled_logprobs':[float(v[token].logprob) for token,v in zip(c.token_ids,c.logprobs)]
                if c.logprobs is not None else None} for c in r.outputs]} for r in responses]
        write(folder/'raw_responses.json',raw)
        if len(raw)!=8 or any(r['prompt_token_ids']!=prompt_ids or len(r['outputs'])!=1 for r in raw):
            raise ValueError('Prompt serialization or group size differs')
        def execute(j):
            sample=folder/f'sample-{j:02d}';sample.mkdir()
            completion=raw[j]['outputs'][0]
            rollout={'task_id':task['id'],'source_sha256':task['source_sha256'],'policy_version':version,
                'prompt_token_ids':prompt_ids,'sampling':SAMPLING,'token_ids':completion['token_ids'],
                'sampled_logprobs':completion['sampled_logprobs'],'sampling_seed':42+8*group+j,
                'finish_reason':completion['finish_reason'],'stop_reason':completion['stop_reason']}
            validate_rollout_identity(rollout,task,version,prompt_ids)
            (sample/'completion.txt').write_text(completion['text']);write(sample/'rollout.json',rollout)
            execution={};failure=False;format_pass=False;judge=None;no_op=False
            if completion['finish_reason']=='length':execution={'status':'truncated','output':None};failure=True
            else:
                try:
                    code=validate_edit_program(parse_answer(completion['text']));audit(code);format_pass=True
                    (sample/'program.py').write_text(code)
                except (ValueError,SyntaxError,KeyError) as exc:
                    execution={'status':'parse_error','output':None,'error':str(exc)[:500]};failure=True
                if format_pass:
                    try:
                        execution=run_code(code,Path(task['image']),sample/'edited.png')
                        failure=confirmed_program_failure(execution)
                    except Exception as exc:execution={'status':'unknown','output':None,'error':str(exc)[:500]}
            if execution.get('status')=='passed' and execution.get('output'):
                no_op=rgb_sha(execution['output'])==task['source_rgb_sha256']
                try:
                    response=queued_judge(a.critic_dir,task['image'],execution['output'],task['instruction'])
                    judge=json.loads((a.critic_dir/'responses'/(response['critic_key']+'.json')).read_text())['judge']
                except Exception as exc:execution['judge_error']=type(exc).__name__+': '+str(exc)[:500]
            outcome=outcome_reward(execution,judge,format_pass=format_pass,confirmed_failure=failure,no_op=no_op)
            result={'rollout':rollout,'outcome':outcome,'execution':execution,'raw_judge':judge}
            write(sample/'outcome.json',result);return result
        with ThreadPoolExecutor(max_workers=8) as pool:samples=list(pool.map(execute,range(8)))
        source.close()
        bundle={'task_id':task['id'],'policy_version':version,'samples':samples,
            'system':SYSTEM,'prompt_instruction':row['instruction'],'protocol':VERSION}
        write(folder/'group_result.json',bundle);return bundle

    while True:
        path=a.queue/'requests'/f'{expected_sequence:06d}.json'
        if not path.exists():time.sleep(.1);continue
        request=json.loads(path.read_text());digest=request.pop('request_sha256')
        if (request.get('run_id')!=a.run_id or request.get('sequence')!=expected_sequence
                or request_digest(request)!=digest or request.get('method') not in ALLOWED):
            raise ValueError('Control request identity mismatch')
        method=request['method'];payload=request['payload'];result=None;stop=False
        try:
            if method=='sample_group':result=sample_group(payload)
            elif method=='start_weight_update':
                if active_update:raise ValueError('Weight update already active')
                engine.collective_rpc(method,timeout=600);active_update=True
            elif method=='update_weights':
                if not active_update:raise ValueError('Weight update was not started')
                info=payload['update_info'];sizes={'bfloat16':2,'float32':4,'int64':8,'int32':4}
                if (set(info['names'])!=expected_names or len(info['names'])!=len(expected_names)
                        or len(info['shapes'])!=len(info['names']) or len(info['dtype_names'])!=len(info['names'])):
                    raise ValueError('Incoming model tensor identity differs')
                count=sum(math.prod(shape)*sizes[dtype] for shape,dtype in zip(info['shapes'],info['dtype_names']))
                if count!=expected_bytes:raise ValueError('Incoming full-model tensor bytes differ')
                engine.collective_rpc(method,timeout=1800,kwargs={'update_info':info})
            elif method=='finish_weight_update':
                if not active_update:raise ValueError('No active weight update')
                engine.collective_rpc(method,timeout=600);clear_updated_weight_caches(engine);active_update=False;version+=1
                result={'policy_version':version,'full_tensor_bytes':expected_bytes,'full_weights_received':True}
                write(a.queue/'weight_sync.json',{'policy_version':version,'full_tensor_bytes':expected_bytes,
                    'finished_at':time.time(),'prefix_cache_reset':True,'multimodal_cache_reset':True})
            elif method=='init_weight_transfer_engine':engine.collective_rpc(method,timeout=600,kwargs={'init_info':payload['init_info']})
            elif method=='shutdown_weight_transfer_engine':engine.collective_rpc(method,timeout=600)
            elif method=='shutdown':engine.llm_engine.engine_core.shutdown(timeout=30);stop=True
            write(a.queue/'responses'/path.name,{'run_id':a.run_id,'request_sha256':digest,'status':'complete','result':result})
        except Exception as exc:
            write(a.queue/'responses'/path.name,{'run_id':a.run_id,'request_sha256':digest,'status':'failed',
                'error':type(exc).__name__+': '+str(exc)[:500]})
            raise
        expected_sequence+=1
        if stop:
            write(a.out/'worker_exit.json',{'exit_code':0,'policy_version':version,'finished_at':time.time()});return


if __name__=='__main__':main()
