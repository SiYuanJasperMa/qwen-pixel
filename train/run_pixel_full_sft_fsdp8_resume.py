"""Resume the native-base full-parameter SFT from a resumable checkpoint.

Restores each rank's FP32 master shard, Adam state, sampler and RNG, then
continues with a warm-restart cosine schedule for the remaining passes. FSDP
construction mirrors run_pixel_full_sft_fsdp8 so flat-parameter sharding matches
the saved shards; every restored tensor is shape- and dtype-checked before use.
"""
from __future__ import annotations
import argparse
import functools
import json
import os
from pathlib import Path
import random
import sys
import time

sys.dont_write_bytecode = True
CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / 'train'))
sys.path.insert(0, str(CODE / 'benchmarks/five_suite_20261128'))
from runtime_bootstrap import configure
configure()
import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import MixedPrecision, ShardingStrategy
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    apply_activation_checkpointing, checkpoint_wrapper, CheckpointImpl)
from checkpoint_io_sync import create_checkpoint_io_group
from full_sft_resume_schedule import (
    warm_restart_lr, continuation_nodes, validate_sampler, shuffle_next_epoch,
    sampler_fingerprint, verify_source_identity)
from run_pixel_full_sft_fsdp8 import AssistantHead, FullSFTModel, export, sha, write


def agree(values):
    """All-reduce min and max so every rank fails on any disagreement."""
    low = torch.tensor(values, dtype=torch.float64, device='cuda')
    high = low.clone()
    dist.all_reduce(low, op=dist.ReduceOp.MIN)
    dist.all_reduce(high, op=dist.ReduceOp.MAX)
    if not torch.equal(low, high):
        raise RuntimeError(f'Ranks disagree on restored state: {low.tolist()} vs {high.tolist()}')
    return low.tolist()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--resume',type=Path,required=True)
    p.add_argument('--data',required=True);p.add_argument('--expected-data-sha256',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--planned-passes',type=int,required=True)
    p.add_argument('--lr',type=float,required=True);p.add_argument('--warmup-steps',type=int,required=True)
    p.add_argument('--checkpoint-io-timeout-seconds',type=int,default=7200)
    args=p.parse_args()
    rank=int(os.environ['RANK']);local=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE'])
    if world!=8:
        raise ValueError('Continuation requires the same eight-rank sharding as the saved state')
    if sha(args.data)!=args.expected_data_sha256:
        raise ValueError('Frozen supervision changed')
    marker_path=args.resume/'checkpoint_complete.json'
    marker=json.loads(marker_path.read_text()) if marker_path.exists() else {}
    if not (marker.get('full_model') and marker.get('includes_vision') and marker.get('resumable_training_state')):
        raise ValueError('Resume source lacks a complete resumable full-model marker')
    resume_step=int(marker['step'])
    source=json.loads((args.resume/'training_identity.json').read_text())
    verify_source_identity(source,expected_data_sha256=args.expected_data_sha256,
        world_size=world,resume_step=resume_step)
    state_path=args.resume/f'training_rank{rank}.pt'
    if not state_path.exists():
        raise FileNotFoundError(f'Missing per-rank training state: {state_path}')
    torch.cuda.set_device(local);device=torch.device('cuda',local);torch.set_num_threads(1)
    dist.init_process_group('nccl',device_id=device)
    io_group=create_checkpoint_io_group(args.checkpoint_io_timeout_seconds)
    args.output.mkdir(parents=True,exist_ok=True)
    if (args.output/'metrics.jsonl').exists():
        raise ValueError('Fresh continuation output required; no blind relaunch')
    from transformers import AutoConfig,AutoModelForImageTextToText,AutoProcessor
    import transformers
    from run_pixel_sft import read_rows,encode
    rows=read_rows(args.data)
    if len(rows)!=source['dataset_rows'] or len(rows)%world:
        raise ValueError('Dataset rows differ from the saved run')
    base_model=source['model']
    processor=AutoProcessor.from_pretrained(base_model)
    processor.image_processor.size={'shortest_edge':source['image_max_pixels'],'longest_edge':source['image_max_pixels']}
    config=AutoConfig.from_pretrained(base_model);config.use_cache=False
    if rank==0:
        print(json.dumps({'phase':'loading_native_for_sharding','resume':str(args.resume)}),flush=True)
        native=AutoModelForImageTextToText.from_pretrained(base_model,dtype=torch.float32,
            attn_implementation='sdpa',device_map={'':'cpu'})
    else:
        with torch.device('meta'):
            native=AutoModelForImageTextToText.from_config(config,dtype=torch.float32,attn_implementation='sdpa')
    native.requires_grad_(True);native.config.use_cache=False
    if any('lora' in name for name,_ in native.named_parameters()):
        raise ValueError('Full baseline must not contain adapters')
    total=sum(p.numel() for p in native.parameters())
    if total!=source['total_parameters']:
        raise ValueError('Parameter count differs from the saved run')
    model=FullSFTModel(native,source['ce_chunk_size'])
    del native
    layer_types={type(m) for m in model.modules() if type(m).__name__.endswith(('DecoderLayer','VisionBlock'))}
    wrap_types=layer_types|{AssistantHead}|{type(m) for m in model.modules() if type(m).__name__=='Qwen3_5VisionModel'}
    def init_empty(module):
        if any(p.is_meta for p in module.parameters(recurse=False)) or any(b.is_meta for b in module.buffers(recurse=False)):
            module.to_empty(device=device,recurse=False)
    model=FSDP(model,auto_wrap_policy=functools.partial(transformer_auto_wrap_policy,transformer_layer_cls=wrap_types),
        param_init_fn=init_empty,device_id=device,sync_module_states=True,use_orig_params=False,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        mixed_precision=MixedPrecision(param_dtype=torch.bfloat16,reduce_dtype=torch.float32,buffer_dtype=torch.bfloat16),
        limit_all_gathers=False,backward_prefetch=None,forward_prefetch=False)
    apply_activation_checkpointing(model,
        checkpoint_wrapper_fn=functools.partial(checkpoint_wrapper,checkpoint_impl=CheckpointImpl.NO_REENTRANT),
        check_fn=lambda m:type(m) in layer_types)
    model.train();params=list(model.parameters())
    optimizer=torch.optim.AdamW(params,lr=args.lr,weight_decay=.01,fused=True)

    print(json.dumps({'phase':'restoring_rank_state','rank':rank,'path':str(state_path)}),flush=True)
    state=torch.load(state_path,map_location='cpu',weights_only=False,mmap=True)
    if state.get('rank')!=rank or state.get('world_size')!=world or state.get('step')!=resume_step:
        raise ValueError('Per-rank state identity mismatch')
    if state['identity']['data_sha256']!=args.expected_data_sha256 or state['identity']['trainer_sha256']!=source['trainer_sha256']:
        raise ValueError('Per-rank state does not belong to the marked checkpoint')
    master=state['master_parameters']
    if len(master)!=len(params):
        raise ValueError(f'Flat-parameter count differs: saved {len(master)}, model {len(params)}')
    restored_bytes=0
    with torch.no_grad():
        for param,saved in zip(params,master):
            if param.shape!=saved.shape or param.dtype!=saved.dtype or saved.dtype!=torch.float32:
                raise ValueError(f'Flat-parameter mismatch: {tuple(param.shape)}/{param.dtype} vs {tuple(saved.shape)}/{saved.dtype}')
            param.copy_(saved)
            restored_bytes+=saved.numel()*saved.element_size()
    optimizer.load_state_dict(state['optimizer'])
    optimizer_steps={int(s['step'].item()) if torch.is_tensor(s['step']) else int(s['step'])
        for s in optimizer.state.values() if 'step' in s}
    if optimizer_steps!={resume_step}:
        raise ValueError(f'Adam step counters differ from resume step: {sorted(optimizer_steps)}')
    index=list(state['sampler_index']);cursor=int(state['sampler_cursor'])
    occurrences=int(state['occurrences']);tokens=int(state['supervised_tokens'])
    index_sha=validate_sampler(index,cursor,len(rows))
    if occurrences!=resume_step*world:
        raise ValueError('Sample occurrences disagree with the resume step')
    random.setstate(state['python_rng']);np.random.set_state(state['numpy_rng'])
    torch.set_rng_state(state['torch_rng']);torch.cuda.set_rng_state(state['cuda_rng'])
    del state,master
    torch.cuda.empty_cache()
    agree([restored_bytes,len(optimizer.state),len(params),sampler_fingerprint(index),cursor])
    # Epoch 2 permutation comes from the restored Python RNG; every rank must agree.
    next_index_sha=shuffle_next_epoch(index)
    agree([sampler_fingerprint(index)])
    cursor=0
    if rank==0:
        write(args.output/'resume_verified.json',{'resumed_from':str(args.resume),'resume_step':resume_step,
            'restored_master_bytes_per_rank':restored_bytes,'flat_parameters':len(params),
            'adam_states':len(optimizer.state),'adam_step':resume_step,'sampler_index_sha256':index_sha,
            'next_epoch_index_sha256':next_index_sha,'ranks_agree':True,
            'rng_restored':['python','numpy','torch','cuda'],'verified_at':time.time()})
        print(json.dumps({'RESUME_VERIFIED':{'step':resume_step,'bytes':restored_bytes,'adam':len(optimizer.state)}}),flush=True)

    identity={'scope':'real_full_parameter_sft_resume','model':base_model,'initialized_from_adapter':False,
        'trainable_parameters':total,'total_parameters':total,
        'vision_trainable_parameters':source['vision_trainable_parameters'],
        'all_parameters_trainable':True,'world_size':world,'global_batch':world,
        'dataset_rows':len(rows),'data_sha256':args.expected_data_sha256,'planned_passes':float(args.planned_passes),
        'master_dtype':'float32','compute_dtype':'bfloat16','optimizer_state_dtype':'float32',
        'lr':args.lr,'warmup_steps':args.warmup_steps,'schedule':'warm_restart_cosine_to_10pct',
        'resume_step':resume_step,'resumed_from':str(args.resume),
        'resume_source_trainer_sha256':source['trainer_sha256'],'resume_source_planned_passes':source['planned_passes'],
        'assistant_only_loss':True,'ce_chunk_size':source['ce_chunk_size'],
        'trainer_sha256':sha(__file__),'torch':str(torch.__version__),'transformers':transformers.__version__,'seed':source['seed'],
        'image_max_pixels':source['image_max_pixels'],'max_seq_len':source['max_seq_len'],'ready_at':time.time()}
    identity.update(checkpoint_io_backend='gloo',checkpoint_io_timeout_seconds=args.checkpoint_io_timeout_seconds)
    write(args.output/f'model_ready_rank{rank}.json',identity)
    print(json.dumps({'MODEL_READY':identity,'rank':rank}),flush=True)

    groups={'vision':[],'language':[]}
    for name,parameter in model.named_parameters():
        group='vision' if '.visual.' in name else 'language'
        if parameter.numel():groups[group].append(parameter)
    samples={g:[(p,p.detach().view(-1)[:128].clone()) for p in ps[:2]] for g,ps in groups.items()}
    steps_per_epoch=len(rows)//world
    target_steps=steps_per_epoch*args.planned_passes
    nodes=set(continuation_nodes(steps_per_epoch,args.planned_passes,resume_step))
    step=resume_step;started=time.time();completed_epochs=resume_step//steps_per_epoch
    if rank==0:print(json.dumps({'EPOCH_START':completed_epochs+1,'step':step,'index_sha256':next_index_sha}),flush=True)
    while step<target_steps:
        if cursor>=len(index):
            next_index_sha=shuffle_next_epoch(index)
            agree([sampler_fingerprint(index)])
            completed_epochs+=1;cursor=0
            if rank==0:print(json.dumps({'EPOCH_START':completed_epochs+1,'step':step,'index_sha256':next_index_sha}),flush=True)
        selected=index[cursor:cursor+world];row=rows[selected[rank]]
        batch=encode(processor,row,device,True,source['max_seq_len'],1.,1.)
        if batch is None:raise ValueError('Frozen training row exceeds token budget: '+row['id'])
        local_tokens=int(batch['labels'].ne(-100).sum())
        loss=model(**batch)
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite full-SFT loss')
        loss.backward()
        first=step==resume_step
        gradient_group={g:sum(float(p.grad.detach().float().square().sum()) for p in ps if p.grad is not None) for g,ps in groups.items()} if first else None
        norm=model.clip_grad_norm_(1.)
        if not torch.isfinite(norm) or norm<=0:raise RuntimeError('Invalid full-SFT gradient')
        step+=1;cursor+=world;occurrences+=world
        lr=warm_restart_lr(step,resume_step,target_steps,args.lr,args.warmup_steps)
        for g in optimizer.param_groups:g['lr']=lr
        optimizer.step()
        if first:
            deltas={g:sum(float((p.detach().view(-1)[:128]-old).abs().sum()) for p,old in pairs) for g,pairs in samples.items()}
            checks=torch.tensor([gradient_group['vision'],gradient_group['language'],deltas['vision'],deltas['language']],dtype=torch.float64,device=device)
            dist.all_reduce(checks)
            if not bool(torch.isfinite(checks).all()) or not bool((checks>0).all()):
                raise RuntimeError('Resumed vision/language gradient and update verification failed: '+str(checks.tolist()))
            if rank==0:write(args.output/'gradient_check.json',{'nonzero_update':True,'includes_vision':True,
                'resumed_from_step':resume_step,'first_continuation_step':step,
                'vision_gradient_squared':float(checks[0]),'language_gradient_squared':float(checks[1]),
                'vision_sample_delta_l1':float(checks[2]),'language_sample_delta_l1':float(checks[3]),
                'trainable_parameters':total,'all_parameters_trainable':True,'initialized_from_adapter':False})
            samples.clear()
        optimizer.zero_grad(set_to_none=True)
        values=torch.tensor([float(loss.detach()),local_tokens],device=device,dtype=torch.float64);dist.all_reduce(values)
        tokens+=int(values[1]);record={'step':step,'loss':float(values[0]/world),'lr':lr,'grad_norm':float(norm),
            'dataset_passes':occurrences/len(rows),'optimized_sample_occurrences':occurrences,'supervised_tokens':tokens,
            'dataset_rows':len(rows),'global_batch':world,'elapsed_seconds':time.time()-started,
            'peak_memory_gib':torch.cuda.max_memory_allocated()/2**30,'resume_step':resume_step}
        if rank==0:
            with (args.output/'metrics.jsonl').open('a') as stream:stream.write(json.dumps(record)+'\n')
            print(json.dumps(record),flush=True)
        final=step==target_steps
        if step in nodes:
            export(model,processor,config,args.output,step,occurrences,tokens,identity,optimizer,rank,world,final,index,cursor,io_group)
    if rank==0:write(args.output/'summary.json',{'completed':step==target_steps,'step':step,
        'dataset_passes':occurrences/len(rows),'full_parameter':True,'includes_vision':True,
        'resumed_from':str(args.resume),'resume_step':resume_step,'planned_passes':args.planned_passes})
    dist.destroy_process_group()


if __name__=='__main__':main()
