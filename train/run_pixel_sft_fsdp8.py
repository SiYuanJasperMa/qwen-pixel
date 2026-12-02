"""Eight-GPU LoRA SFT with named optimizer migration and exposure-based LR.

Frozen BF16 backbone and FP32 LoRA leaves are wrapped separately. Original
single-GPU checkpoints stay immutable; global batch changes are recorded.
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
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import FullStateDictConfig, StateDictType, ShardingStrategy
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    apply_activation_checkpointing, checkpoint_wrapper, CheckpointImpl)
from torch.distributed.fsdp.wrap import _or_policy, lambda_auto_wrap_policy, transformer_auto_wrap_policy


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 ** 2), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)


def named_optimizer(saved):
    if saved.get('version') == 'qwen_pixel_fsdp_state_v1':
        return saved['optimizer']
    names = saved['param_names']
    groups = []
    for group in saved['optimizer']['param_groups']:
        groups.append({**group, 'params': [names[index] for index in group['params']]})
    return {'state': {names[index]: value for index, value in saved['optimizer']['state'].items()},
            'param_groups': groups}


def load_cpu(model_path, checkpoint, image_max_pixels):
    """Load weights on host memory before FSDP moves and shards each layer."""
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from pixel.adapter_identity import validate_adapter_base
    identity = validate_adapter_base(str(checkpoint), model_path)
    print(json.dumps({'phase': 'loading_cpu', 'adapter_identity': identity}), flush=True)
    processor_path = checkpoint if (checkpoint / 'processor_config.json').exists() else model_path
    processor = AutoProcessor.from_pretrained(processor_path)
    if hasattr(processor, 'image_processor') and hasattr(processor.image_processor, 'size'):
        processor.image_processor.size = {'shortest_edge': image_max_pixels,
                                          'longest_edge': image_max_pixels}
    model = AutoModelForImageTextToText.from_pretrained(
        model_path, dtype=torch.bfloat16, attn_implementation='sdpa',
        device_map={'': 'cpu'})
    model = PeftModel.from_pretrained(model, str(checkpoint), is_trainable=True)
    if any(p.device.type != 'cpu' for p in model.parameters()):
        raise ValueError('FSDP initialization must start with host-resident parameters')
    print(json.dumps({'phase': 'cpu_weights_loaded'}), flush=True)
    return model, processor


def wrap(model, layer_types, device, replicated_lora=False):
    trainable_leaf = functools.partial(lambda_auto_wrap_policy,
        lambda_fn=lambda module: not list(module.children()) and
        any(p.requires_grad for p in module.parameters(recurse=False)))
    # Qwen reads visual.dtype before calling visual.forward. Give the visual
    # model its own flat parameter so this dtype lookup survives root sharding.
    boundary_types = layer_types | {type(module) for module in model.modules()
                                   if type(module).__name__ == 'Qwen3_5VisionModel'}
    transformer = functools.partial(transformer_auto_wrap_policy, transformer_layer_cls=boundary_types)
    policy = transformer if replicated_lora else functools.partial(_or_policy, policies=[trainable_leaf, transformer])
    # Small frozen FP32 state (e.g. DeltaNet A_log/dt_bias) retains original dtype.
    ignored = [p for p in model.parameters() if
               (replicated_lora and p.requires_grad) or
               (not p.requires_grad and p.dtype != torch.bfloat16)]
    for parameter in ignored:
        parameter.data = parameter.data.to(device)
    wrapped = FSDP(model, auto_wrap_policy=policy, ignored_states=ignored,
        device_id=device, sharding_strategy=ShardingStrategy.FULL_SHARD,
        use_orig_params=False, sync_module_states=True, limit_all_gathers=False,
        backward_prefetch=None, forward_prefetch=False)
    apply_activation_checkpointing(wrapped,
        checkpoint_wrapper_fn=functools.partial(checkpoint_wrapper, checkpoint_impl=CheckpointImpl.NO_REENTRANT),
        check_fn=lambda module: type(module) in layer_types)
    return wrapped


def reduce_replicated_gradients(parameters, device, world):
    """Average LoRA gradients in one packed collective, preserving unused state."""
    used = torch.tensor([p.grad is not None for p in parameters], device=device, dtype=torch.int64)
    dist.all_reduce(used)
    active = [p for p, count in zip(parameters, used.tolist()) if count]
    packed = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1)
                        for p in active])
    dist.all_reduce(packed); packed.div_(world)
    offset = 0
    for parameter in active:
        gradient = packed[offset:offset + parameter.numel()].view_as(parameter)
        if parameter.grad is None:
            parameter.grad = gradient.clone()
        else:
            parameter.grad.copy_(gradient)
        offset += parameter.numel()


class TinyDecoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.base = torch.nn.Linear(32, 32, bias=False, dtype=torch.bfloat16)
        self.base.weight.requires_grad_(False)
        self.lora_A = torch.nn.Linear(32, 4, bias=False, dtype=torch.float32)
        self.lora_B = torch.nn.Linear(4, 32, bias=False, dtype=torch.float32)
    def forward(self, x):
        return self.base(x) + self.lora_B(self.lora_A(x.float())).to(x.dtype)


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.layer = TinyDecoder()
    def forward(self, x):
        return self.layer(x)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model'); parser.add_argument('--data')
    parser.add_argument('--output', required=True)
    parser.add_argument('--resume-from')
    parser.add_argument('--wait-checkpoint-seconds', type=int, default=7200)
    parser.add_argument('--planned-passes', type=float, default=2.)
    parser.add_argument('--local-accum', type=int, default=1)
    parser.add_argument('--source-accum', type=int, default=2)
    parser.add_argument('--source-lr', type=float, default=2e-5)
    parser.add_argument('--source-warmup', type=int, default=604)
    parser.add_argument('--max-seq-len', type=int, default=8192)
    parser.add_argument('--image-max-pixels', type=int, default=262144)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max-updates', type=int, default=0)
    parser.add_argument('--checkpoint-passes', type=float, default=.25)
    parser.add_argument('--replicated-lora', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    rank = int(os.environ['RANK']); local = int(os.environ['LOCAL_RANK'])
    world = int(os.environ['WORLD_SIZE']); device = torch.device('cuda', local)
    if world != 8:
        raise ValueError('This experiment requires exactly eight ranks')
    torch.cuda.set_device(local); torch.set_num_threads(1)
    dist.init_process_group('nccl', device_id=device)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    output = Path(args.output); output.mkdir(parents=True, exist_ok=True)
    if rank == 0 and (output / 'metrics.jsonl').exists():
        raise ValueError('Use a fresh output; no blind relaunch of an existing run')
    saved = None; processor = None; peft_model = None
    if args.smoke:
        raw_model = TinyModel().to(device)
        params = [p for p in raw_model.parameters() if p.requires_grad]
        names = [n for n, p in raw_model.named_parameters() if p.requires_grad]
        old_optimizer = torch.optim.AdamW(params, lr=args.source_lr, weight_decay=.01)
        x = torch.randn(2, 32, device=device, dtype=torch.bfloat16, requires_grad=True)
        raw_model(x).float().square().mean().backward(); old_optimizer.step(); old_optimizer.zero_grad()
        saved = {'version': 'qwen_pixel_training_state_v1', 'optimizer': old_optimizer.state_dict(),
                 'param_names': names, 'step': 1}
        del old_optimizer
        layer_types = {TinyDecoder}; rows = []; occurrences = 0; tokens = 0
        initial_source_step = 1; index = []; cursor = 0; target = 16
    else:
        if not args.model or not args.data or not args.resume_from:
            raise ValueError('Real SFT requires model, frozen data and resume checkpoint')
        checkpoint = Path(args.resume_from); deadline = time.time() + args.wait_checkpoint_seconds
        while not (checkpoint / 'training_state.pt').is_file():
            if time.time() > deadline:
                raise TimeoutError('Requested checkpoint has not completed saving')
            if rank == 0:
                print(json.dumps({'phase': 'waiting_checkpoint', 'checkpoint': str(checkpoint)}), flush=True)
            time.sleep(10)
        saved = torch.load(checkpoint / 'training_state.pt', map_location='cpu', weights_only=False)
        if sha(checkpoint / 'adapter_model.safetensors') != saved['weights_sha256']:
            raise ValueError('Checkpoint adapter does not match its training state')
        from run_pixel_sft import read_rows
        peft_model, processor = load_cpu(args.model, checkpoint, args.image_max_pixels)
        raw_model = peft_model; raw_model.config.use_cache = False
        raw_model.enable_input_require_grads(); raw_model.train()
        names = [name for name, p in raw_model.named_parameters() if p.requires_grad]
        if saved.get('version') == 'qwen_pixel_training_state_v1':
            if names != saved['param_names']:
                raise ValueError('Original optimizer parameter names/order changed')
            if sha(args.data) != saved['identity']['data_sha256']:
                raise ValueError('Frozen supervision differs from source checkpoint')
            occurrences = saved['step'] * args.source_accum
        else:
            if sha(args.data) != saved['data_sha256']:
                raise ValueError('Frozen supervision differs from distributed checkpoint')
            occurrences = saved['optimized_sample_occurrences']
        tokens = saved['supervised_tokens']; initial_source_step = saved['step']
        index = list(saved['index']); cursor = saved['cursor']
        random.setstate(saved['python_rng']); np.random.set_state(saved['numpy_rng'])
        torch.set_rng_state(saved['torch_rng'])
        rows = read_rows(args.data)
        if sorted(index) != list(range(len(rows))):
            raise ValueError('Saved sampler does not cover the frozen dataset')
        target = int(len(rows) * args.planned_passes)
        if occurrences >= target or (not args.max_updates and (target - occurrences) % (world * args.local_accum)):
            raise ValueError('Resume exposure must leave complete eight-rank batches')
        layer_types = {type(module) for module in raw_model.modules()
                       if type(module).__name__.endswith('DecoderLayer')}
        if not layer_types:
            raise ValueError('Cannot identify transformer decoder layers for FSDP')
    full_optimizer = named_optimizer(saved)
    original_trainable = {n: p for n, p in raw_model.named_parameters() if p.requires_grad}
    model = wrap(raw_model, layer_types, device, args.replicated_lora)
    trainable = [original_trainable[n] for n in names] if args.replicated_lora else [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.source_lr, weight_decay=.01)
    if args.replicated_lora:
        name_to_index = {name: i for i, name in enumerate(names)}
        sharded = {'state': {name_to_index[n]: value for n, value in full_optimizer['state'].items()},
                   'param_groups': [{**g, 'params': [name_to_index[n] for n in g['params']]}
                                    for g in full_optimizer['param_groups']]}
    else:
        sharded = FSDP.optim_state_dict_to_load(model, optimizer, full_optimizer)
    optimizer.load_state_dict(sharded)
    del full_optimizer, sharded
    initial = [p.detach().clone() for p in trainable]
    if args.smoke:
        torch.manual_seed(args.seed + rank)
    identity = {'scope': 'engineering_smoke' if args.smoke else 'real_sft',
        'world_size': world, 'local_accum': args.local_accum, 'global_batch': world * args.local_accum,
        'source_global_batch': args.source_accum, 'source_checkpoint': args.resume_from,
        'model': args.model, 'data': args.data, 'data_sha256': sha(args.data) if args.data else None,
        'source_optimizer_step': initial_source_step, 'source_sample_occurrences': occurrences,
        'planned_passes': args.planned_passes, 'target_sample_occurrences': target,
        'optimizer_state_restored': True, 'cuda_rng_topology_changed': True,
        'frozen_non_bf16_parameters_ignored': True,
        'lora_storage_dtype': 'float32', 'backbone_dtype': 'bfloat16',
        'initial_load_device': 'cpu' if not args.smoke else 'cuda',
        'lora_replication': args.replicated_lora,
        'gradient_reduction': 'packed_mean_all_reduce' if args.replicated_lora else 'fsdp_reduce_scatter',
        'trainer_sha256': sha(__file__), 'torch': str(torch.__version__)}
    write(output / ('model_ready_rank' + str(rank) + '.json'), identity)
    print(json.dumps({'MODEL_READY': identity, 'rank': rank}), flush=True)
    next_save = (int(occurrences / (len(rows) * args.checkpoint_passes)) + 1) * len(rows) * args.checkpoint_passes if rows else target
    started = time.time(); updates = 0; optimizer.zero_grad(set_to_none=True)
    while occurrences < target:
        losses = []; ids = []; local_tokens = 0
        for micro in range(args.local_accum):
            if args.smoke:
                x = torch.randn(2, 32, device=device, dtype=torch.bfloat16, requires_grad=True)
                loss = model(x).float().square().mean(); local_tokens += 2
                ids.append('engine-smoke-rank' + str(rank))
            else:
                indices = []
                for _ in range(world):
                    if cursor == len(index):
                        random.shuffle(index); cursor = 0
                    indices.append(index[cursor]); cursor += 1
                row = rows[indices[rank]]
                from run_pixel_sft import encode
                batch = encode(processor, row, device, True, args.max_seq_len, 1., 1.)
                if batch is None:
                    raise ValueError('Frozen qualified row exceeds the distributed input budget: ' + row['id'])
                local_tokens += int((batch['labels'] != -100).sum())
                loss = model(**batch, use_cache=False).loss; ids.append(row['id'])
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite distributed SFT loss')
            (loss / args.local_accum).backward(); losses.append(float(loss.detach()))
        if args.replicated_lora:
            reduce_replicated_gradients(trainable, device, world)
            norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        else:
            norm = model.clip_grad_norm_(1.0)
        if not torch.isfinite(norm) or norm <= 0:
            raise RuntimeError('Invalid distributed gradient')
        occurrences += world * args.local_accum
        virtual_step = occurrences / args.source_accum
        fraction = min(1., occurrences / target)
        lr = args.source_lr * min(1., virtual_step / args.source_warmup) * (.1 + .9 * .5 * (1 + math.cos(math.pi * fraction)))
        for group in optimizer.param_groups:
            group['lr'] = lr
        optimizer.step(); optimizer.zero_grad(set_to_none=True); updates += 1
        values = torch.tensor([sum(losses) / len(losses), local_tokens], device=device, dtype=torch.float64)
        dist.all_reduce(values); tokens += int(values[1])
        gathered = [None] * world
        dist.all_gather_object(gathered, ids)
        delta = torch.stack([(p.detach() - old).abs().sum() for p, old in zip(trainable, initial)]).sum() if updates == 1 else None
        if delta is not None:
            dist.all_reduce(delta)
            if delta <= 0:
                raise RuntimeError('Distributed optimizer did not change adapter parameters')
            if rank == 0:
                write(output / 'gradient_check.json', {'nonzero_update': True,
                    'parameter_delta_l1': float(delta), 'world_size': world, 'optimizer_restored': True,
                    'scope': identity['scope']})
            initial.clear()
        record = {'step': initial_source_step + updates, 'distributed_updates': updates,
            'loss': float(values[0] / world), 'lr': lr, 'grad_norm': float(norm),
            'supervised_tokens': tokens, 'optimized_sample_occurrences': occurrences,
            'dataset_passes': occurrences / len(rows) if rows else None,
            'dataset_rows': len(rows), 'global_batch': world * args.local_accum,
            'sample_ids': [sid for group in gathered for sid in group],
            'elapsed_seconds': time.time() - started,
            'peak_memory_gib': torch.cuda.max_memory_allocated() / 2**30}
        if rank == 0:
            with (output / 'metrics.jsonl').open('a') as stream:
                stream.write(json.dumps(record) + '\n')
            print(json.dumps(record), flush=True)
        finished = occurrences == target or (args.max_updates and updates >= args.max_updates)
        if finished or occurrences >= next_save:
            if args.smoke:
                if rank == 0:
                    write(output / 'summary.json', {'scope': 'engineering_smoke',
                        'world_size': world, 'optimizer_updates': updates, 'nonzero_update': True})
            else:
                checkpoint = output / ('checkpoint-' + str(int(occurrences / args.source_accum)))
                with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT,
                        FullStateDictConfig(offload_to_cpu=True, rank0_only=True)):
                    weights = model.state_dict()
                full_opt = named_optimizer({'version': 'qwen_pixel_training_state_v1',
                    'param_names': names, 'optimizer': optimizer.state_dict()}) if args.replicated_lora else FSDP.optim_state_dict(model, optimizer)
                if rank == 0:
                    checkpoint.mkdir(parents=True, exist_ok=True)
                    peft_model.save_pretrained(checkpoint, state_dict=weights)
                    processor.save_pretrained(checkpoint)
                    write(checkpoint / 'run_state.json', {'step': record['step'], 'arguments': vars(args),
                        'stats': record, 'distributed_identity': identity})
                    state = {'version': 'qwen_pixel_fsdp_state_v1', 'checkpoint': str(checkpoint),
                        'weights_sha256': sha(checkpoint / 'adapter_model.safetensors'),
                        'data_sha256': sha(args.data), 'optimizer': full_opt, 'step': record['step'],
                        'optimized_sample_occurrences': occurrences, 'supervised_tokens': tokens,
                        'index': index, 'cursor': cursor, 'python_rng': random.getstate(),
                        'numpy_rng': np.random.get_state(), 'torch_rng': torch.get_rng_state()}
                    torch.save(state, checkpoint / 'training_state.pt')
                    write(output / 'summary.json', {'scope': 'real_sft', 'completed': occurrences == target,
                        'world_size': world, 'optimizer_updates': updates, 'dataset_passes': record['dataset_passes'],
                        'checkpoint': str(checkpoint), 'nonzero_update': True})
                next_save += len(rows) * args.checkpoint_passes
            if finished:
                break
    dist.barrier(); dist.destroy_process_group()


if __name__ == '__main__':
    main()
