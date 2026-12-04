"""Fresh native Qwen4 full-parameter SFT with CPU Adam state offload."""
import argparse
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from qwen4_pixel.io import authorization, configure, encode, sha, write


def export(engine, processor, config, source, output, step, identity, rank, io_group):
    from safetensors.torch import save_file
    import torch
    import torch.distributed as dist
    folder = output / f'checkpoint-{step}'
    if rank == 0:
        folder.mkdir(parents=True)
    dist.barrier(group=io_group)
    weights = engine._zero3_consolidated_16bit_state_dict()
    if rank == 0:
        current, chunks, size = {}, [], 0
        for name, value in weights.items():
            value = value.detach().cpu().contiguous().clone()
            n = value.numel() * value.element_size()
            if current and size + n > 4 * 1024 ** 3:
                chunks.append(current)
                current, size = {}, 0
            current[name] = value
            size += n
        if current:
            chunks.append(current)
        mapping, hashes, total = {}, {}, 0
        for index, chunk in enumerate(chunks, 1):
            name = f'model-{index:05d}-of-{len(chunks):05d}.safetensors'
            save_file(chunk, str(folder / name), metadata={'format': 'pt'})
            hashes[name] = sha(folder / name)
            for key, tensor in chunk.items():
                mapping[key] = name
                total += tensor.numel() * tensor.element_size()
        write(folder / 'model.safetensors.index.json',
              {'metadata': {'total_size': total}, 'weight_map': mapping})
        config.save_pretrained(folder)
        processor.save_pretrained(folder)
        # Preserve the pinned model's native tokenizer implementation.
        for path in Path(source).glob('*.py'):
            shutil.copy2(path, folder / path.name)
        for name in ['tiktoken.model', 'generation_config.json']:
            path = Path(source) / name
            if path.exists() and not (folder / name).exists():
                shutil.copy2(path, folder / name)
        write(folder / 'training_identity.json', {**identity, 'step': step,
              'dataset_passes': step * 8 / identity['dataset_rows'],
              'weight_files_sha256': hashes, 'full_model': True,
              'resumable_optimizer_state': False})
        write(folder / 'checkpoint_complete.json', {'step': step,
              'full_model': True, 'includes_vision': True,
              'resumable_training_state': False, 'completed_at': time.time()})
        print(json.dumps({'checkpoint_complete': str(folder), 'step': step}), flush=True)
        del chunks, weights, current
    dist.barrier(group=io_group)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--project', type=Path, required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--expected-data-sha256', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--runtime', type=Path, required=True)
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--warmup-steps', type=int, default=76)
    p.add_argument('--max-seq-len', type=int, default=8192)
    p.add_argument('--save-quarter', action='store_true')
    p.add_argument('--limit-steps', type=int, default=0)
    args = p.parse_args()
    authorization(args.project, 'sft')
    configure(args.runtime)
    import torch
    import torch.distributed as dist
    import deepspeed
    from deepspeed.utils import safe_get_local_fp32_param
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from transformers.integrations.deepspeed import HfDeepSpeedConfig
    rank, local, world = [int(os.environ[k]) for k in ['RANK', 'LOCAL_RANK', 'WORLD_SIZE']]
    if world != 8:
        raise ValueError('This full SFT run requires exactly eight GPUs')
    if sha(args.data) != args.expected_data_sha256:
        raise ValueError('Frozen training data changed')
    rows = [json.loads(l) for l in args.data.read_text().splitlines() if l.strip()]
    if len(rows) != 20120 or any('messages' in r for r in rows):
        raise ValueError('Expected the unchanged 20,120 source-only observation rows')
    torch.cuda.set_device(local)
    # torchrun defaults to one intra-op thread per rank; the CPU optimizer needs more.
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '1')))
    deepspeed.init_distributed('nccl', timeout=timedelta(seconds=7200))
    io_group = dist.new_group(backend='gloo', timeout=timedelta(seconds=7200))
    if rank == 0:
        if args.output.exists():
            raise ValueError('Fresh SFT output required')
        args.output.mkdir(parents=True)
    dist.barrier()
    random.seed(42)
    torch.manual_seed(42)
    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
    processor.image_processor.size = {'shortest_edge': 262144, 'longest_edge': 262144}
    # The pod's CUDA 12.1 toolkit cannot build DeepSpeed's CPUAdam for the CUDA 13
    # build of torch, so the fused torch kernel applies the same AdamW update.
    betas, eps, weight_decay = [.9, .999], 1e-8, .01
    ds_config = {
        'train_batch_size': 8, 'train_micro_batch_size_per_gpu': 1,
        'gradient_accumulation_steps': 1, 'gradient_clipping': 1.,
        'bf16': {'enabled': True},
        'zero_optimization': {'stage': 3,
            'offload_optimizer': {'device': 'cpu', 'pin_memory': False},
            'reduce_bucket_size': 33554432, 'stage3_prefetch_bucket_size': 33554432,
            'stage3_param_persistence_threshold': 10000,
            'stage3_gather_16bit_weights_on_model_save': True},
        'steps_per_print': 100, 'wall_clock_breakdown': False,
        'zero_force_ds_cpu_optimizer': False}
    ds_context = HfDeepSpeedConfig(ds_config)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, trust_remote_code=True, dtype=torch.bfloat16,
        attn_implementation='sdpa', use_kernels=False)
    model.requires_grad_(True)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    named = list(model.named_parameters())
    # The n-gram hash table is one 41 GB parameter whose dense gradient would not
    # fit beside its gathered weight, so every other parameter stays trainable.
    frozen = [n for n, v in named if n.endswith('ple.ple_embedding.ngram_embedding.weight')]
    if len(frozen) != 1:
        raise ValueError('Expected exactly one n-gram embedding table')
    for name in frozen:
        model.get_parameter(name).requires_grad_(False)
    trainable = [(n, v) for n, v in named if v.requires_grad]
    total = sum(getattr(parameter, 'ds_numel', parameter.numel()) for _, parameter in trainable)
    visual = [(n, v) for n, v in trainable if 'visual' in n or 'vision' in n]
    language = [(n, v) for n, v in trainable if 'visual' not in n and 'vision' not in n]
    if not visual or not language:
        raise ValueError('Full language and vision parameter scope required')
    if any('lora' in n.lower() for n, _ in named):
        raise ValueError('Full SFT must not contain adapters')
    basic = torch.optim.AdamW([v for _, v in trainable], lr=args.lr, betas=betas,
                              eps=eps, weight_decay=weight_decay, fused=True)
    engine, optimizer, _, _ = deepspeed.initialize(model=model, optimizer=basic, config=ds_config)
    identity = {'model': args.model, 'method': 'full_parameter_sft',
        'dataset_rows': len(rows), 'data_sha256': args.expected_data_sha256,
        'trainable_parameters': total, 'all_parameters_trainable': False,
        'frozen_parameters': frozen,
        'frozen_reason': 'n-gram hash table: dense gradient cannot fit beside its gathered weight',
        'includes_vision': True, 'initialized_from_adapter': False,
        'world_size': world, 'planned_epochs': 1, 'global_batch': 8,
        'assistant_only_loss': True, 'native_encoder': 'Qwen4 reference token IDs',
        'reasoning_effort': 'off', 'image_max_pixels': 262144,
        'max_seq_len': args.max_seq_len, 'lr': args.lr, 'warmup_steps': args.warmup_steps,
        'betas': betas, 'eps': eps, 'weight_decay': weight_decay,
        'optimizer': 'torch.optim.AdamW(fused=True) on CPU, FP32 master/state, ZeRO-3 optimizer offload',
        'parameter_offload': False, 'cpu_threads_per_rank': torch.get_num_threads(),
        'deepspeed': deepspeed.__version__, 'torch': str(torch.__version__),
        'trainer_sha256': sha(__file__), 'checkpoint_optimizer_state': False,
        'mtp_speculative_decoding': False, 'limit_steps': args.limit_steps or None,
        'ready_at': time.time()}
    write(args.output / f'model_ready_rank{rank}.json', identity)
    # Inspect small local FP32 master partitions; never gather a whole n-gram table.
    probes = {}
    for group, candidates in [('vision', visual), ('language', language)]:
        candidate = next((item for item in candidates if 'norm' in item[0]), candidates[0])
        value = safe_get_local_fp32_param(candidate[1])
        probes[group] = (candidate[1], value[:128].detach().clone() if value is not None else None)
    order = list(range(len(rows)))
    random.shuffle(order)
    target_steps = len(rows) // world
    if args.limit_steps:
        # A labelled smoke run stops early and still exports its last checkpoint.
        target_steps = min(target_steps, args.limit_steps)
    saves = {target_steps}
    if args.save_quarter:
        saves.add(math.ceil(target_steps * .25))
    started = time.time()
    log = (args.output / 'metrics.jsonl').open('a', buffering=1) if rank == 0 else None
    engine.train()
    for offset in range(target_steps):
        authorization(args.project, 'sft')
        row = rows[order[offset * world + rank]]
        batch = encode(processor, row, supervised=True, max_length=args.max_seq_len)
        batch = {k: v.to(engine.device) for k, v in batch.items()}
        local_tokens = int(batch['labels'].ne(-100).sum())
        result = engine(**batch, use_cache=False)
        loss = result.loss
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite SFT loss')
        engine.backward(loss)
        step = offset + 1
        lr = args.lr * min(1., step / args.warmup_steps) * (
            .1 + .9 * .5 * (1 + math.cos(math.pi * step / target_steps)))
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        before = engine.global_steps
        engine.step()
        if engine.global_steps != before + 1:
            raise RuntimeError('Expected a real optimizer step')
        stats = torch.tensor([float(loss.detach()), local_tokens], device=engine.device)
        dist.all_reduce(stats)
        if step == 1:
            deltas = []
            for group in ['vision', 'language']:
                parameter, old = probes[group]
                value = safe_get_local_fp32_param(parameter)
                deltas.append(float((value[:128] - old).abs().sum())
                              if value is not None and old is not None else 0.)
            evidence = torch.tensor(deltas, device=engine.device)
            dist.all_reduce(evidence)
            if rank == 0:
                write(args.output / 'gradient_check.json', {'step': 1,
                    'vision_master_delta_l1': float(evidence[0]),
                    'language_master_delta_l1': float(evidence[1]),
                    'optimizer_step_applied': True, 'full_parameter_scope': True})
            if not (evidence > 0).all():
                raise RuntimeError('First vision/language master parameter update not verified')
        if rank == 0:
            metric = {'step': step, 'dataset_passes': step * 8 / len(rows),
                      'loss': float(stats[0] / world), 'supervised_tokens': int(stats[1]),
                      'lr': lr, 'elapsed_seconds': time.time() - started,
                      'peak_gpu_gb': round(torch.cuda.max_memory_allocated() / 1e9, 1),
                      'reserved_gpu_gb': round(torch.cuda.max_memory_reserved() / 1e9, 1),
                      'optimizer_step_applied': True, 'recorded_at': time.time()}
            log.write(json.dumps(metric) + '\n')
            write(args.output / 'state.json', metric)
            print(json.dumps(metric), flush=True)
        if step in saves:
            export(engine, processor, model.config, args.model,
                   args.output, step, identity, rank, io_group)
    if rank == 0:
        write(args.output / 'summary.json', {**identity, 'optimizer_updates': target_steps,
              'completed': True, 'smoke': bool(args.limit_steps), 'completed_at': time.time()})
        log.close()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
