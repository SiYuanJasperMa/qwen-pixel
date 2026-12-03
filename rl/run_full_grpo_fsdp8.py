"""Eight-GPU native full-parameter GRPO with live vLLM weight synchronization.

Starts only after the verified user-selected one-epoch model, stop receipt, complete validation
and training-only reward diagnostic. No adapters, target-image inputs or old
LoRA smoke are accepted. The first real update verifies both vision and language.
"""
import argparse
import functools
import hashlib
import json
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode=True
CODE=Path(__file__).resolve().parents[1]
for directory in [CODE,CODE/'rl',CODE/'scripts',CODE/'pixel',CODE/'benchmarks/five_suite_20261128']:
    sys.path.insert(0,str(directory))
from full_grpo_queue import QueueClient,write
from full_grpo_protocol import VERSION,SAMPLING,REWARD_WEIGHTS,group_statistics,validate_rollout_identity,reward_telemetry
from full_grpo_runtime import configure


def read(path):return json.loads(Path(path).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def init_uid_weight_engine(rank, workers, client, source, device):
    """Official NCCL UID handshake, avoiding the IPv4-only TCPStore wrapper."""
    import base64
    from concurrent.futures import ThreadPoolExecutor
    from vllm.distributed.device_communicators.pynccl_wrapper import NCCLLibrary
    from vllm.distributed.weight_transfer.nccl_common import uid_init_process_group
    from vllm.distributed.weight_transfer.nccl_engine import NCCLTrainerWeightTransferEngine
    engine=NCCLTrainerWeightTransferEngine(client=client,source=source,is_sender=rank==0,
        packed=True,packed_buffer_size_bytes=64*1024**2,packed_num_buffers=2)
    if rank==0:
        unique_id=bytes(NCCLLibrary().ncclGetUniqueId())
        payload={'rank_offset':1,'world_size':1+workers,
            'nccl_unique_id_b64':base64.b64encode(unique_id).decode('ascii'),
            'packed':True,'packed_buffer_size_bytes':64*1024**2,'packed_num_buffers':2}
        with ThreadPoolExecutor(max_workers=1) as pool:
            future=pool.submit(client.init_weight_transfer_engine,payload)
            engine.model_update_group=uid_init_process_group(unique_id,0,1+workers,device)
            future.result()
    return engine


def verify_release():
    identity=read(CODE/'release_identity.json');commit=identity['commit_sha']
    if len(commit)!=40 or CODE.name!=commit or any(c not in '0123456789abcdef' for c in commit):
        raise ValueError('RL must run from its verified fixed-commit release')
    for name in ['rl/run_full_grpo_fsdp8.py','rl/full_grpo_math.py','rl/full_grpo_queue.py',
                 'rl/full_grpo_runtime.py','rl/full_grpo_protocol.py','rl/full_vllm_rollout_worker.py',
                 'rl/full_outcome_critic.py','rl/diagnose_full_grpo_vllm.py','rl/full_grpo_activation.py']:
        if sha(CODE/name)!=identity['files_sha256'].get(name):raise ValueError('Released RL code changed: '+name)
    return commit


def activation_gate(args):
    from full_grpo_activation import selected_source_gate
    runs=args.project/'benchmarks/five_suite_20261128/runs'
    source_gate=selected_source_gate(args.project,args.model,args.sft_evaluation)
    diagnostic=read(args.diagnostic/'summary.json');ready=read(args.diagnostic/'model_ready.json')
    phase=read(runs/'FULL_RL27_PHASE_PLAN_20261203.json')
    if (args.diagnostic/'activation_receipt.json').exists():
        from full_grpo_activation import verify_bounded_diagnostic_handoff
        diagnostic_gate=verify_bounded_diagnostic_handoff(args.project,args.diagnostic)
    else:
        done=read(args.diagnostic/'worker_exit.json')
        if diagnostic.get('groups_complete')!=16 or done.get('exit_code')!=0:
            raise ValueError('Complete or bounded diagnostic evidence is missing')
        diagnostic_gate={'kind':'complete_diagnostic','groups_complete':16}
    if not (diagnostic.get('groups_scheduled')==16
            and diagnostic.get('groups_with_nonzero_variance',0)>0
            and diagnostic.get('optimizer_updates')==0
            and ready.get('model')==str(args.model) and ready.get('reward_weights')==REWARD_WEIGHTS
            and ready.get('training_tasks_sha256')==phase['diagnostic_tasks_sha256']
            and sha(args.tasks)==phase['training_tasks_sha256']):
        raise ValueError('Training-only reward diagnostic is incomplete or mismatched')
    return {**source_gate,
            'diagnostic_gate':diagnostic_gate,
            'diagnostic_pending_groups_excluded':diagnostic.get('pending_groups'),
            'diagnostic_summary_sha256':sha(args.diagnostic/'summary.json'),
            'tasks_sha256':sha(args.tasks),'model_identity_sha256':sha(args.model/'training_identity.json')}


def reference_digest(model):
    digest=hashlib.sha256()
    for name,p in model.named_parameters():
        if p.requires_grad:raise ValueError('Reference parameter became trainable')
        digest.update(name.encode());digest.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def agree_errors(error,io_group):
    values=[None]*dist.get_world_size()
    dist.all_gather_object(values,error,group=io_group)
    if any(values):raise ValueError('Rank validation failed: '+repr(values))


def load_fsdp(path,rank,device,trainable):
    from transformers import AutoConfig,AutoModelForImageTextToText
    from torch.distributed.fsdp import CPUOffload
    config=AutoConfig.from_pretrained(path);config.use_cache=False
    dtype=torch.float32 if trainable else torch.bfloat16
    if rank==0:
        native=AutoModelForImageTextToText.from_pretrained(path,dtype=dtype,device_map={'':'cpu'},attn_implementation='sdpa')
    else:
        with torch.device('meta'):
            native=AutoModelForImageTextToText.from_config(config,dtype=dtype,attn_implementation='sdpa')
        from full_grpo_math import materialize_meta_on_cpu
        native=materialize_meta_on_cpu(native)
    native.requires_grad_(trainable)
    native.config.use_cache=False
    if any('lora' in name for name,_ in native.named_parameters()):raise ValueError('Adapters are not full-parameter RL')
    total=sum(p.numel() for p in native.parameters())
    if total!=27356728560:raise ValueError('Full native model parameter count differs')
    model=FullGRPOModel(native);del native
    layers={type(m) for m in model.modules() if type(m).__name__.endswith(('DecoderLayer','VisionBlock'))}
    wrap=layers|{TokenLogprobHead}|{type(m) for m in model.modules() if type(m).__name__=='Qwen3_5VisionModel'}
    def init_empty(module):
        if any(p.is_meta for p in module.parameters(recurse=False)) or any(b.is_meta for b in module.buffers(recurse=False)):
            module.to_empty(device=device,recurse=False)
    model=FSDP(model,auto_wrap_policy=functools.partial(transformer_auto_wrap_policy,transformer_layer_cls=wrap),
        param_init_fn=init_empty,device_id=device,sync_module_states=True,use_orig_params=False,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        mixed_precision=MixedPrecision(param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32 if trainable else torch.bfloat16,buffer_dtype=torch.bfloat16),
        cpu_offload=CPUOffload(offload_params=not trainable),limit_all_gathers=True,
        backward_prefetch=None,forward_prefetch=False)
    if trainable:
        apply_activation_checkpointing(model,
            checkpoint_wrapper_fn=functools.partial(checkpoint_wrapper,checkpoint_impl=CheckpointImpl.NO_REENTRANT),
            check_fn=lambda m:type(m) in layers)
    model.eval()  # probabilities must match rollout; gradients remain enabled for policy
    return model,config,total


class FSDPWeightSource:
    """FSDP1 gather on all ranks, then bounded BF16 tensors from sender memory."""
    def __init__(self,model,rank,io_group,device):
        self.model=model;self.rank=rank;self.io_group=io_group;self.device=device;self.weights={};self.meta=[]
    def refresh(self):
        from vllm.distributed.weight_transfer.base import ParamMeta
        torch.cuda.empty_cache()
        with FSDP.state_dict_type(self.model,StateDictType.FULL_STATE_DICT,
                FullStateDictConfig(offload_to_cpu=True,rank0_only=True)):
            weights=self.model.state_dict()
        descriptions=[(n,str(torch.bfloat16 if p.is_floating_point() else p.dtype).split('.')[-1],list(p.shape))
                      for n,p in weights.items()] if self.rank==0 else None
        values=[descriptions];dist.broadcast_object_list(values,src=0,group=self.io_group)
        self.meta=[ParamMeta(n,getattr(torch,d),tuple(s)) for n,d,s in values[0]]
        self.weights=weights if self.rank==0 else {}
    def metadata(self):return self.meta
    def __iter__(self):
        if self.rank==0:
            for m in self.meta:
                value=self.weights[m.name].to(device=self.device,dtype=m.dtype).contiguous()
                yield m.name,value
                del value
    def release(self):self.weights={};torch.cuda.empty_cache()


def export_checkpoint(model,processor,config,out,update,identity,rank,io_group):
    from safetensors.torch import save_file
    dest=out/f'checkpoint-update-{update}';dest.mkdir(parents=True,exist_ok=True)
    with FSDP.state_dict_type(model,StateDictType.FULL_STATE_DICT,
            FullStateDictConfig(offload_to_cpu=True,rank0_only=True)):
        weights=model.state_dict()
    def save_weights():
        shards=[];part={};size=0
        for name,p in weights.items():
            p=p.detach().to(dtype=torch.bfloat16 if p.is_floating_point() else p.dtype).contiguous()
            count=p.numel()*p.element_size()
            if part and size+count>4*1024**3:shards.append(part);part={};size=0
            part[name]=p;size+=count
        if part:shards.append(part)
        index={};hashes={};total=0
        for i,part in enumerate(shards,1):
            name=f'model-{i:05d}-of-{len(shards):05d}.safetensors'
            save_file(part,str(dest/name),metadata={'format':'pt'});hashes[name]=sha(dest/name)
            for key,p in part.items():index[key]=name;total+=p.numel()*p.element_size()
        write(dest/'model.safetensors.index.json',{'metadata':{'total_size':total},'weight_map':index})
        config.save_pretrained(dest);processor.save_pretrained(dest)
        write(dest/'training_identity.json',{**identity,'optimizer_updates':update,
            'full_model':True,'includes_vision':True,'export_dtype':'bfloat16','weight_files_sha256':hashes})
        return
    error=None
    if rank==0:
        try:save_weights()
        except Exception as exc:error=type(exc).__name__+': '+str(exc)[:500]
    agree_errors(error,io_group)
    del weights
    if rank==0:write(dest/'checkpoint_complete.json',{'optimizer_updates':update,'full_model':True,
        'includes_vision':True,'method':'full_parameter_grpo','resumable_training_state':False,'finished_at':time.time()})
    dist.barrier(group=io_group)


def main():
    p=argparse.ArgumentParser()
    for name in ['project','model','tasks','sft-evaluation','diagnostic','out','queue','runtime']:
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--run-id',required=True);p.add_argument('--transfer-host',required=True)
    p.add_argument('--transfer-port',type=int,required=True)
    p.add_argument('--updates',type=int,default=100);p.add_argument('--max-groups',type=int,default=1000)
    p.add_argument('--lr',type=float,default=1e-6);p.add_argument('--beta',type=float,default=.01)
    p.add_argument('--group-size',type=int,default=8);p.add_argument('--temperature',type=float,default=.8)
    p.add_argument('--max-new-tokens',type=int,default=6144);p.add_argument('--clip',type=float,default=.2)
    p.add_argument('--rollout-workers',type=int,default=1)
    p.add_argument('--wait-diagnostic',action='store_true')
    p.add_argument('--transfer-mode',choices=['tcp','uid'],default='tcp')
    a=p.parse_args()
    for key,value in vars(a).items():
        if isinstance(value,Path):setattr(a,key,value.resolve())
    if (a.group_size,a.temperature,a.max_new_tokens,a.clip)!=(8,.8,6144,.2):
        raise ValueError('RL group/sampling/clip differs from the frozen recipe')
    if a.rollout_workers not in (1,2,4):raise ValueError('Supported rollout TP widths are 1/2/4')
    code_commit=verify_release();configure(a.runtime)
    if a.wait_diagnostic:
        from full_grpo_activation import wait_for_diagnostic
        wait_for_diagnostic(a.project,a.diagnostic)
    gate=activation_gate(a)
    if a.out.exists():raise ValueError('Existing RL output requires explicit diagnosis, never blind restart')
    rank=int(os.environ['RANK']);local=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE'])
    if world!=8 or a.updates!=100:raise ValueError('Current full-RL recipe requires eight ranks and 100 effective updates')
    global torch,dist,FSDP,StateDictType,FullStateDictConfig,MixedPrecision,ShardingStrategy
    global transformer_auto_wrap_policy,apply_activation_checkpointing,checkpoint_wrapper,CheckpointImpl
    global FullGRPOModel,TokenLogprobHead
    import torch
    import torch.distributed as dist
    from datetime import timedelta
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp import StateDictType,FullStateDictConfig,MixedPrecision,ShardingStrategy
    from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import apply_activation_checkpointing,checkpoint_wrapper,CheckpointImpl
    from full_grpo_math import FullGRPOModel,TokenLogprobHead,grpo_loss
    from pixel.oneshot_io import encode_oneshot
    from api_probe import SYSTEM,PROMPT
    from transformers import AutoProcessor
    torch.cuda.set_device(local);device=torch.device('cuda',local);torch.set_num_threads(1)
    dist.init_process_group('nccl',device_id=device,timeout=timedelta(seconds=1800))
    io_group=dist.new_group(backend='gloo',timeout=timedelta(seconds=7200))
    if rank==0:a.out.mkdir(parents=True)
    dist.barrier(group=io_group)
    tasks=[json.loads(v) for v in a.tasks.read_text().splitlines()]
    if any(t.get('split')!='train' or t.get('construction_mode')!='rft' or 'answer' in t for t in tasks):
        raise ValueError('Only protected source-only training tasks are accepted')
    import random
    random.Random(42).shuffle(tasks)
    policy,config,total=load_fsdp(a.model,rank,device,True)
    reference,_,_=load_fsdp(a.model,rank,device,False)
    processor=AutoProcessor.from_pretrained(a.model)
    processor.image_processor.size={'shortest_edge':262144,'longest_edge':262144}
    reference_sha=reference_digest(reference)
    identities=[None]*world;dist.all_gather_object(identities,reference_sha,group=io_group)
    identity={'run_id':a.run_id,'method':'full_parameter_grpo','model':str(a.model),
        'trainable_parameters':total,'all_parameters_trainable':True,'includes_vision':True,
        'initialized_from_adapter':False,'new_optimizer':True,'master_dtype':'float32','compute_dtype':'bfloat16',
        'reference_dtype':'bfloat16','reference_cpu_offload':True,'reference_shard_sha256':identities,
        'world_size':8,'group_size':8,'sampling':SAMPLING,'reward_weights':REWARD_WEIGHTS,
        'reward_protocol':VERSION,'lr':a.lr,'beta':a.beta,'clip':.2,'dropout_disabled':True,
        'gate':gate,'code_commit':code_commit,'trainer_sha256':sha(__file__),'torch_version':str(torch.__version__)}
    write(a.out/f'model_ready_rank{rank}.json',identity)
    optimizer=torch.optim.AdamW(policy.parameters(),lr=a.lr,weight_decay=0.,fused=True)
    groups={'vision':[],'language':[]}
    for name,param in policy.named_parameters():
        if param.numel():groups['vision' if '.visual.' in name else 'language'].append(param)
    if not groups['vision'] or not groups['language']:raise ValueError('Missing vision or language policy shards')
    client=QueueClient(a.queue,a.run_id,timeout=3600) if rank==0 else None
    if rank==0:
        deadline=time.monotonic()+1800
        while not (a.queue/'model_ready.json').exists():
            if time.monotonic()>deadline:raise TimeoutError('Rollout model readiness did not arrive')
            time.sleep(5)
        ready=read(a.queue/'model_ready.json')
        if (ready.get('run_id')!=a.run_id or ready.get('model')!=str(a.model)
                or ready.get('tensor_parallel_size')!=a.rollout_workers):raise ValueError('Rollout worker identity mismatch')
    source=FSDPWeightSource(policy,rank,io_group,device)
    from vllm.distributed.weight_transfer.nccl_engine import NCCLTrainerInitInfo,NCCLTrainerWeightTransferEngine
    if a.transfer_mode=='uid':
        engine=init_uid_weight_engine(rank,a.rollout_workers,client,source,device)
    else:
        engine=NCCLTrainerWeightTransferEngine.trainer_init(
            NCCLTrainerInitInfo(rank=rank,master_address=a.transfer_host,master_port=a.transfer_port,world_size=1+a.rollout_workers,
                packed=True,packed_buffer_size_bytes=64*1024**2,packed_num_buffers=2),client=client,source=source)
    source.refresh();engine.send_weights();source.release();dist.barrier(group=io_group)
    updates=0;started=time.time()
    for group in range(a.max_groups):
        if read(a.project/'TRAINING_POLICY.json').get('rl_requested') is not True:
            raise RuntimeError('RL authorization withdrawn; preserve current run')
        task=tasks[group%len(tasks)]
        bundle=client.call('sample_group',{'task':task,'group':group,'policy_version':updates}) if rank==0 else None
        values=[bundle];dist.broadcast_object_list(values,src=0,group=io_group);bundle=values[0]
        stats=group_statistics([s['outcome'] for s in bundle['samples']])
        record={'group':group,'task_id':task['id'],'optimizer_updates':updates,**stats,
                **reward_telemetry([s['outcome'] for s in bundle['samples']]),
                'updated':False,'recorded_at':time.time()}
        if rank==0:
            write(a.out/'reward_events'/f'group{group:06d}.json',
                  {**record,'policy_version':updates,'evidence_kind':'sampled_training_rewards'})
        if stats['eligible']:
            sample=bundle['samples'][rank];rollout=sample['rollout']
            error=None
            try:
                if bundle['system']!=SYSTEM or bundle['prompt_instruction']!=PROMPT.format(instruction=task['instruction']):
                    raise ValueError('Rollout changed the frozen source-only prompt')
                row={'id':task['id'],'image':task['image'],'system':SYSTEM,
                     'instruction':PROMPT.format(instruction=task['instruction']),'target_token_ids':rollout['token_ids']}
                inputs=encode_oneshot(processor,row,device,True,16384)
                if inputs is None:raise ValueError('Sampled program exceeds the declared training context')
                prompt_ids=inputs['input_ids'][0,:len(rollout['prompt_token_ids'])].tolist()
                validate_rollout_identity(rollout,task,updates,prompt_ids)
            except Exception as exc:error=type(exc).__name__+': '+str(exc)[:300]
            agree_errors(error,io_group)
            with torch.no_grad():ref=reference(**inputs,temperature=.8).detach()
            old=torch.tensor(rollout['sampled_logprobs'],device=device,dtype=torch.float32)
            optimizer.zero_grad(set_to_none=True)
            probes={g:[(v,v.detach().view(-1)[:128].clone()) for v in ps[:2]] for g,ps in groups.items()} if updates==0 else {}
            current=policy(**inputs,temperature=.8)
            error=None
            try:
                loss,probability=grpo_loss(current,old,ref,float(stats['advantages'][rank]),a.beta)
                if updates==0 and probability['mean_abs_old_logprob_difference']>.1:
                    raise ValueError('Initial HF/vLLM sampled probability parity failed')
            except Exception as exc:error=type(exc).__name__+': '+str(exc)[:300]
            agree_errors(error,io_group)
            loss.backward()
            gradient={g:sum(float(v.grad.detach().float().square().sum()) for v in ps if v.grad is not None)
                      for g,ps in groups.items()} if updates==0 else {}
            norm=policy.clip_grad_norm_(1.)
            if not torch.isfinite(norm) or norm<=0:raise ValueError('Missing finite nonzero full-policy gradient')
            optimizer.step();updates+=1
            write(a.out/'optimizer_events'/f'update{updates:06d}_rank{rank}.json',
                {'optimizer_updates':updates,'group':group,'rank':rank,
                 'optimizer_step_applied':True,'full_update_canary_verified':updates>1,
                 'time':time.time()})
            if updates==1:
                delta={g:sum(float((v.detach().view(-1)[:128]-before).abs().sum()) for v,before in pairs)
                       for g,pairs in probes.items()}
                checks=torch.tensor([gradient['vision'],gradient['language'],delta['vision'],delta['language']],device=device,dtype=torch.float64)
                dist.all_reduce(checks)
                if not bool(torch.isfinite(checks).all()) or not bool((checks>0).all()):raise ValueError('Real vision/language update canary failed')
                agree_errors(None if reference_digest(reference)==reference_sha else 'Frozen reference changed',io_group)
                if rank==0:write(a.out/'gradient_check.json',{'nonzero_update':True,'includes_vision':True,
                    'all_parameters_trainable':True,'trainable_parameters':total,'optimizer_updates':1,
                    'vision_gradient_squared':float(checks[0]),'language_gradient_squared':float(checks[1]),
                    'vision_sample_delta_l1':float(checks[2]),'language_sample_delta_l1':float(checks[3]),
                    'reference_unchanged':True,'probability_parity':probability})
            values=torch.tensor([float(loss.detach()),probability['mean_token_kl'],probability['clipped_token_fraction']],device=device)
            dist.all_reduce(values);values/=world
            record.update(updated=True,optimizer_updates=updates,loss=float(values[0]),mean_token_kl=float(values[1]),
                clipped_token_fraction=float(values[2]),grad_norm=float(norm),elapsed_seconds=time.time()-started)
            del inputs,current,old,ref,loss,probes
            optimizer.zero_grad(set_to_none=True)
            source.refresh();engine.send_weights();source.release();dist.barrier(group=io_group)
            if updates in (25,50,100):export_checkpoint(policy,processor,config,a.out,updates,identity,rank,io_group)
        if rank==0:
            with (a.out/'metrics.jsonl').open('a') as stream:stream.write(json.dumps(record)+'\n')
            write(a.out/'state.json',{'stage':'training' if updates else 'waiting_first_effective_update',
                'optimizer_updates':updates,'rollout_groups':group+1,'rl_started':updates>0,
                'updated_at':time.time(),'latest':record})
            print(json.dumps(record),flush=True)
        if updates>=a.updates:break
    agree_errors(None if reference_digest(reference)==reference_sha else 'Reference changed during RL',io_group)
    if rank==0:
        write(a.out/'summary.json',{'optimizer_updates':updates,'requested_updates':a.updates,
            'completed':updates==a.updates,'reference_unchanged':True,'rl_started':updates>0,'finished_at':time.time()})
        client.call('shutdown')
    engine.shutdown();dist.destroy_process_group()


if __name__=='__main__':main()
