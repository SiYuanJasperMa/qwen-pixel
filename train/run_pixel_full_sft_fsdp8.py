"""Native-base full-parameter SFT, including vision, on exactly eight GPUs.

FP32 master weights/Adam state, BF16 computation, assistant-only chunked CE.
Independent from all LoRA checkpoints. Completed model exports are HF/vLLM
readable; incomplete exports never receive the completion marker.
"""
from __future__ import annotations
import argparse
import functools
import hashlib
import json
import math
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
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import MixedPrecision, ShardingStrategy, StateDictType, FullStateDictConfig
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    apply_activation_checkpointing, checkpoint_wrapper, CheckpointImpl)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024**2),b''):
            h.update(block)
    return h.hexdigest()


def write(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n'); tmp.replace(path)


class AssistantHead(torch.nn.Module):
    def __init__(self,head,chunk_size):
        super().__init__()
        self.weight=head.weight
        if head.bias is not None:
            raise ValueError('This native model must have a bias-free LM head')
        self.chunk_size=chunk_size

    def forward(self,hidden,labels):
        hidden=hidden[...,:-1,:].reshape(-1,hidden.shape[-1])
        labels=labels[...,1:].reshape(-1)
        selected=labels.ne(-100)
        hidden=hidden[selected]; labels=labels[selected]
        if not labels.numel():
            raise ValueError('No assistant labels')
        def summed_ce(x,weight,y):
            return F.cross_entropy(F.linear(x,weight).float(),y,reduction='sum')
        parts=[checkpoint(summed_ce,hidden[i:i+self.chunk_size],self.weight,
                          labels[i:i+self.chunk_size],use_reentrant=False)
               for i in range(0,labels.numel(),self.chunk_size)]
        return torch.stack(parts).sum()/labels.numel()


class FullSFTModel(torch.nn.Module):
    def __init__(self,native,chunk_size):
        super().__init__(); self.model=native.model
        self.lm_head=AssistantHead(native.lm_head,chunk_size)
    def forward(self,labels,**batch):
        outputs=self.model(**batch,use_cache=False,return_dict=True)
        return self.lm_head(outputs.last_hidden_state,labels)


def export(model,processor,config,output,step,occurrences,tokens,identity,optimizer,rank,world,final,index,cursor,io_group):
    from checkpoint_io_sync import wait_for_checkpoint_io
    dest=output/f'checkpoint-{step}'; dest.mkdir(parents=True,exist_ok=True)
    with FSDP.state_dict_type(model,StateDictType.FULL_STATE_DICT,
                             FullStateDictConfig(offload_to_cpu=True,rank0_only=True)):
        weights=model.state_dict()
    if rank==0:
        from safetensors.torch import save_file
        mapping={}; shards=[]; current={}; size=0
        for name,value in weights.items():
            value=value.detach().to(dtype=torch.bfloat16 if value.is_floating_point() else value.dtype).contiguous()
            nbytes=value.numel()*value.element_size()
            if current and size+nbytes>4*1024**3:
                shards.append(current);current={};size=0
            current[name]=value;size+=nbytes
        if current: shards.append(current)
        total=0; hashes={}
        for i,shard in enumerate(shards,1):
            filename=f'model-{i:05d}-of-{len(shards):05d}.safetensors'
            save_file(shard,str(dest/filename),metadata={'format':'pt'})
            for name,value in shard.items():
                mapping[name]=filename;total+=value.numel()*value.element_size()
            hashes[filename]=sha(dest/filename)
            print(json.dumps({'CHECKPOINT_SHARD_COMPLETE':filename,'step':step,'shards':len(shards)}),flush=True)
        write(dest/'model.safetensors.index.json',{'metadata':{'total_size':total},'weight_map':mapping})
        config.save_pretrained(dest);processor.save_pretrained(dest)
        write(dest/'training_identity.json',{**identity,'step':step,'dataset_passes':occurrences/identity['dataset_rows'],
            'optimized_sample_occurrences':occurrences,'supervised_tokens':tokens,'weight_files_sha256':hashes,
            'export_dtype':'bfloat16','full_model':True,'includes_vision':True})
        del shards,weights,current
    wait_for_checkpoint_io(io_group)
    # Only the final checkpoint stores FP32 master + optimizer shards. Earlier
    # exports serve evaluation; no repeated 300 GB optimizer snapshots.
    if final:
        state={'version':'full_sft_fsdp8_v1','rank':rank,'world_size':world,'step':step,
            'identity':identity,'optimizer':optimizer.state_dict(),
            'master_parameters':[p.detach().cpu() for p in model.parameters()],
            'sampler_index':index,'sampler_cursor':cursor,'python_rng':random.getstate(),
            'numpy_rng':np.random.get_state(),'torch_rng':torch.get_rng_state(),
            'cuda_rng':torch.cuda.get_rng_state(),'occurrences':occurrences,'supervised_tokens':tokens}
        torch.save(state,dest/f'training_rank{rank}.pt')
        del state
    wait_for_checkpoint_io(io_group)
    if rank==0:
        write(dest/'checkpoint_complete.json',{'step':step,'dataset_passes':occurrences/identity['dataset_rows'],
            'full_model':True,'includes_vision':True,'resumable_training_state':final,'completed_at':time.time()})
        print(json.dumps({'CHECKPOINT_COMPLETE':str(dest),'step':step}),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',required=True);p.add_argument('--data',required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--expected-data-sha256',required=True);p.add_argument('--planned-passes',type=float,default=1.)
    p.add_argument('--lr',type=float,default=1e-5);p.add_argument('--warmup-steps',type=int,default=76)
    p.add_argument('--max-seq-len',type=int,default=8192);p.add_argument('--image-max-pixels',type=int,default=262144)
    p.add_argument('--ce-chunk-size',type=int,default=128);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--max-updates',type=int,default=0)
    p.add_argument('--checkpoint-io-timeout-seconds',type=int,default=7200)
    args=p.parse_args()
    rank=int(os.environ['RANK']);local=int(os.environ['LOCAL_RANK']);world=int(os.environ['WORLD_SIZE'])
    if world!=8 or args.planned_passes!=1:
        raise ValueError('Current full-SFT authorization: eight ranks, one epoch')
    if sha(args.data)!=args.expected_data_sha256:
        raise ValueError('Frozen supervision changed')
    torch.cuda.set_device(local);device=torch.device('cuda',local);torch.set_num_threads(1)
    dist.init_process_group('nccl',device_id=device)
    from checkpoint_io_sync import create_checkpoint_io_group
    io_group=create_checkpoint_io_group(args.checkpoint_io_timeout_seconds)
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    args.output.mkdir(parents=True,exist_ok=True)
    if (args.output/'metrics.jsonl').exists():
        raise ValueError('Fresh full-SFT output required; no blind relaunch')
    from transformers import AutoConfig,AutoModelForImageTextToText,AutoProcessor
    import transformers
    from run_pixel_sft import read_rows,encode
    rows=read_rows(args.data)
    if len(rows)!=20120 or len(rows)%world:
        raise ValueError('Expected unchanged 20,120-row comparison dataset')
    processor=AutoProcessor.from_pretrained(args.model)
    processor.image_processor.size={'shortest_edge':args.image_max_pixels,'longest_edge':args.image_max_pixels}
    config=AutoConfig.from_pretrained(args.model);config.use_cache=False
    if rank==0:
        print(json.dumps({'phase':'loading_native_fp32_cpu','adapter':None}),flush=True)
        native=AutoModelForImageTextToText.from_pretrained(args.model,dtype=torch.float32,
            attn_implementation='sdpa',device_map={'':'cpu'})
    else:
        with torch.device('meta'):
            native=AutoModelForImageTextToText.from_config(config,dtype=torch.float32,attn_implementation='sdpa')
    native.requires_grad_(True);native.config.use_cache=False
    if any('lora' in name for name,_ in native.named_parameters()):
        raise ValueError('Full baseline must not contain adapters')
    total=sum(p.numel() for p in native.parameters())
    vision=sum(p.numel() for name,p in native.named_parameters() if '.visual.' in name)
    if not vision or any(not p.requires_grad for p in native.parameters()):
        raise ValueError('All native parameters, including vision, must train')
    model=FullSFTModel(native,args.ce_chunk_size)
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
    model.train(); params=list(model.parameters())
    optimizer=torch.optim.AdamW(params,lr=args.lr,weight_decay=.01,fused=True)
    identity={'scope':'real_full_parameter_sft','model':args.model,'initialized_from_adapter':False,
        'trainable_parameters':total,'total_parameters':total,'vision_trainable_parameters':vision,
        'all_parameters_trainable':True,'world_size':world,'global_batch':world,
        'dataset_rows':len(rows),'data_sha256':args.expected_data_sha256,'planned_passes':1.,
        'master_dtype':'float32','compute_dtype':'bfloat16','optimizer_state_dtype':'float32',
        'lr':args.lr,'warmup_steps':args.warmup_steps,'assistant_only_loss':True,'ce_chunk_size':args.ce_chunk_size,
        'trainer_sha256':sha(__file__),'torch':str(torch.__version__),'transformers':transformers.__version__,'seed':args.seed,
        'image_max_pixels':args.image_max_pixels,'max_seq_len':args.max_seq_len,'ready_at':time.time()}
    identity.update(checkpoint_io_backend='gloo',checkpoint_io_timeout_seconds=args.checkpoint_io_timeout_seconds)
    write(args.output/f'model_ready_rank{rank}.json',identity)
    print(json.dumps({'MODEL_READY':identity,'rank':rank}),flush=True)
    groups={'vision':[],'language':[]}
    for name,parameter in model.named_parameters():
        group='vision' if '.visual.' in name else 'language'
        if parameter.numel():groups[group].append(parameter)
    samples={g:[(p,p.detach().view(-1)[:128].clone()) for p in ps[:2]] for g,ps in groups.items()}
    index=list(range(len(rows)));random.shuffle(index);cursor=0;occurrences=0;tokens=0;step=0;started=time.time()
    target_steps=len(rows)//world
    nodes={math.ceil(target_steps*.25),math.ceil(target_steps*.5),target_steps}
    while cursor<len(index):
        selected=index[cursor:cursor+world];row=rows[selected[rank]]
        batch=encode(processor,row,device,True,args.max_seq_len,1.,1.)
        if batch is None:raise ValueError('Frozen training row exceeds token budget: '+row['id'])
        local_tokens=int(batch['labels'].ne(-100).sum())
        loss=model(**batch)
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite full-SFT loss')
        loss.backward()
        gradient_group={g:sum(float(p.grad.detach().float().square().sum()) for p in ps if p.grad is not None) for g,ps in groups.items()} if step==0 else None
        norm=model.clip_grad_norm_(1.)
        if not torch.isfinite(norm) or norm<=0:raise RuntimeError('Invalid full-SFT gradient')
        step+=1;cursor+=world;occurrences+=world
        lr=args.lr*min(1.,step/args.warmup_steps)*(.1+.9*.5*(1+math.cos(math.pi*step/target_steps)))
        for g in optimizer.param_groups:g['lr']=lr
        optimizer.step()
        if step==1:
            deltas={g:sum(float((p.detach().view(-1)[:128]-old).abs().sum()) for p,old in pairs) for g,pairs in samples.items()}
            checks=torch.tensor([gradient_group['vision'],gradient_group['language'],deltas['vision'],deltas['language']],dtype=torch.float64,device=device)
            dist.all_reduce(checks)
            if not bool(torch.isfinite(checks).all()) or not bool((checks>0).all()):
                raise RuntimeError('Full-parameter vision/language gradient and update verification failed: '+str(checks.tolist()))
            if rank==0:write(args.output/'gradient_check.json',{'nonzero_update':True,'includes_vision':True,
                'vision_gradient_squared':float(checks[0]),'language_gradient_squared':float(checks[1]),
                'vision_sample_delta_l1':float(checks[2]),'language_sample_delta_l1':float(checks[3]),
                'trainable_parameters':total,'all_parameters_trainable':True,'initialized_from_adapter':False})
            samples.clear()
        optimizer.zero_grad(set_to_none=True)
        values=torch.tensor([float(loss.detach()),local_tokens],device=device,dtype=torch.float64);dist.all_reduce(values)
        tokens+=int(values[1]);record={'step':step,'loss':float(values[0]/world),'lr':lr,'grad_norm':float(norm),
            'dataset_passes':occurrences/len(rows),'optimized_sample_occurrences':occurrences,'supervised_tokens':tokens,
            'dataset_rows':len(rows),'global_batch':world,'elapsed_seconds':time.time()-started,
            'peak_memory_gib':torch.cuda.max_memory_allocated()/2**30}
        if rank==0:
            with (args.output/'metrics.jsonl').open('a') as stream:stream.write(json.dumps(record)+'\n')
            print(json.dumps(record),flush=True)
        final=step==target_steps
        if step in nodes or (args.max_updates and step>=args.max_updates):
            export(model,processor,config,args.output,step,occurrences,tokens,identity,optimizer,rank,world,final,index,cursor,io_group)
        if args.max_updates and step>=args.max_updates:break
    if rank==0:write(args.output/'summary.json',{'completed':step==target_steps,'step':step,
        'dataset_passes':occurrences/len(rows),'full_parameter':True,'includes_vision':True})
    dist.destroy_process_group()


if __name__=='__main__':main()
