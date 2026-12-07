"""Native full SFT: FSDP CPU core masters plus independently owned n-gram rows.

This entry requires the phase plan to explicitly allow launch. The entry's
presence and CPU checks do not certify GPU execution or a complete checkpoint.
"""
import argparse
from datetime import timedelta
import functools
import hashlib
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


def request_matches(plan, args):
    root = args.plan.resolve().parent
    if Path(args.model).resolve() != (root / plan['model_directory']).resolve():
        raise ValueError('Model directory differs from the pinned phase plan')
    if args.data.resolve() != Path(plan['sft']['data_file']).resolve():
        raise ValueError('Training file differs from the frozen phase plan')
    if args.output.resolve() != (root / plan['sft_output']).resolve():
        raise ValueError('Use only the bound fresh SFT output, never the pretrained snapshot')
    if not args.runtime.resolve().is_relative_to(root):
        raise ValueError('Runtime files and caches must stay on the bound cloud storage')
    for name, actual, expected in [
        ('data SHA', args.expected_data_sha256, plan['sft']['data_sha256']),
        ('epochs', args.epochs, plan['sft']['epochs']),
        ('updates', args.expected_updates, plan['sft']['expected_updates']),
        ('batch', args.global_batch, plan['sft']['global_batch']),
        ('LR', args.lr, plan['sft']['lr']),
        ('warmup', args.warmup_steps, plan['sft']['warmup_steps']),
        ('context', args.max_seq_len, plan['sft']['max_seq_len'])]:
        if actual != expected:
            raise ValueError('Frozen training setting differs: ' + name)
    if args.image_max_pixels != plan['validation']['image_max_pixels']:
        raise ValueError('Frozen source image budget differs')
    if (args.epochs != 1 or args.global_batch != 8 or args.expected_updates != 2515
            or plan['sft']['rows'] != 20120 or not plan['sft']['includes_vision']):
        raise ValueError('Bind the full-parameter, vision-inclusive one-epoch experiment')


def launch_allowed(plan):
    return (plan['sft'].get('automatically_launch') is True
            and plan['sft'].get('execution_status') == 'approved_for_full_sft')


def resource_gate(plan, plan_path):
    from datetime import datetime, timezone
    config = plan['sft'].get('native_trainer', {})
    path = config.get('resource_verification')
    if not path:
        raise ValueError('Fresh direct evidence of an authorized available eight-GPU target is required')
    value = json.loads((plan_path.parent / path).read_text())
    mode = value.get('availability_mode', 'idle')
    if mode == 'elastic_keepalive':
        available = value.get('verified_available_gpu_count')
        if (plan.get('keepalive_policy') != 'preserve_elastic_keepalive'
                or value.get('only_verified_elastic_standby') is not True):
            raise ValueError('Elastic standby availability lacks current authorization/evidence')
    elif mode == 'idle':
        available = value.get('verified_idle_gpu_count')
    else:
        raise ValueError('Unknown GPU availability policy')
    if (value.get('control_plane') != plan['control_plane']
            or value.get('job_run_id') != plan['training_job']
            or value.get('trial_id') != plan['trial_id']
            or value.get('pod_name') != plan['pod_name']
            or available != 8):
        raise ValueError('Resource verification does not bind the current available eight-GPU target')
    age = (datetime.now(timezone.utc) - datetime.fromisoformat(value['checked_at'].replace('Z', '+00:00'))).total_seconds()
    if not 0 <= age <= 300:
        raise ValueError('Resource verification is stale; read the target again before launch')
    if os.environ.get('MERLIN_JOB_ID') != plan['training_job'] or os.environ.get('ARNOLD_TRIAL_ID') != plan['trial_id']:
        raise ValueError('The training process is not on the verified current resource')


def stage(name, rank):
    print(json.dumps({'stage': name, 'rank': rank, 'at': time.time()}), flush=True)


def assistant_loss(hidden, weight, labels, chunk_size):
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
    if chunk_size < 1:
        raise ValueError('Positive assistant CE chunk size required')
    hidden = hidden[..., :-1, :].reshape(-1, hidden.shape[-1])
    labels = labels[..., 1:].reshape(-1)
    selected = labels.ne(-100)
    hidden, labels = hidden[selected], labels[selected]
    if not labels.numel():
        raise ValueError('No supervised assistant labels')
    def part(x, w, y):
        return F.cross_entropy(F.linear(x, w).float(), y, reduction='sum')
    parts = [checkpoint(part, hidden[i:i + chunk_size], weight, labels[i:i + chunk_size],
                        use_reentrant=False) for i in range(0, len(labels), chunk_size)]
    return torch.stack(parts).sum() / labels.numel()


def loss_model(native, chunk_size):
    import torch
    class AssistantHead(torch.nn.Module):
        def __init__(self, head):
            super().__init__()
            if head.bias is not None:
                raise ValueError('Expected the native bias-free language head')
            self.weight = head.weight
        def forward(self, hidden, labels):
            return assistant_loss(hidden, self.weight, labels, chunk_size)
    class FullSFTModel(torch.nn.Module):
        def __init__(self, base, head):
            super().__init__()
            self.model, self.lm_head = base, AssistantHead(head)
        def forward(self, labels, **batch):
            result = self.model(**batch, use_cache=False, return_dict=True)
            return self.lm_head(result.last_hidden_state, labels)
    return FullSFTModel(native.model, native.lm_head)


def core_parameters(model, owned_parameter):
    parameters = [p for p in model.parameters() if p is not owned_parameter]
    if not parameters or any(not p.requires_grad for p in parameters):
        raise ValueError('All core parameters must be trainable')
    if len({id(p) for p in parameters}) != len(parameters):
        raise ValueError('Duplicate core parameter storage')
    return parameters


def collective_check(group, error, stage):
    import torch
    import torch.distributed as dist
    flag = torch.tensor(int(error is not None), dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=group)
    if flag.item():
        raise RuntimeError(stage + ': ' + (str(error) if error else 'another rank failed'))


def final_checkpoint(model, row, processor, args, identity, expected_spec, step, rank, io_group):
    import torch
    import torch.distributed as dist
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp import StateDictType, FullStateDictConfig
    from safetensors.torch import save_file
    from qwen4_pixel.ngram_checkpoint import export_fragment
    from qwen4_pixel.checkpoint_candidate import assemble_candidate
    if step != args.expected_updates:
        raise ValueError('Only the complete requested epoch may receive a completion marker')
    folder = args.output / f'checkpoint-{step}'
    error = None
    if rank == 0:
        try:
            if folder.exists():
                raise ValueError('Preserve prior checkpoint output; never overwrite it')
            folder.mkdir(parents=True)
        except Exception as exc:
            error = exc
    collective_check(io_group, error, 'Checkpoint destination preflight failed')
    dist.barrier(group=io_group)
    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT,
                             FullStateDictConfig(offload_to_cpu=True, rank0_only=True)):
        weights = model.state_dict()
    full_table = row.gather_full_weight_cpu(export_group=io_group)
    error, verdict = None, None
    if rank == 0:
        try:
            weights.pop(identity['ngram_parameter'], None)
            expected_core = {k: v for k, v in expected_spec.items()
                             if not k.startswith(identity['ngram_parameter'].removesuffix('.weight') + '.shard_')}
            if set(weights) != set(expected_core):
                raise ValueError('FSDP core export lacks the complete native saved state')
            mapping, hashes, current, size, number = {}, {}, {}, 0, 0
            def flush():
                nonlocal current, size, number
                number += 1
                name = f'core-{number:05d}.safetensors'
                save_file(current, str(folder / name))
                hashes[name] = sha(folder / name)
                mapping.update({key: name for key in current})
                current, size = {}, 0
            for name, value in weights.items():
                value = value.detach().cpu().to(dtype=torch.bfloat16 if value.is_floating_point()
                                                else value.dtype).contiguous().clone()
                nbytes = value.numel() * value.element_size()
                if current and size + nbytes > 4 * 1024 ** 3:
                    flush()
                current[name], size = value, size + nbytes
            if current:
                flush()
            total = sum(math.prod(v['shape']) * (8 if v['dtype'] == 'I64' else 2)
                        for v in expected_core.values())
            write(folder / 'core.index.part.json', {'metadata': {'total_size': total},
                  'weight_map': mapping, 'files_sha256': hashes})
            export_fragment(full_table, folder, identity['ngram_parameter'],
                            prohibited_source_root=args.model)
            candidate = assemble_candidate(folder, ['core.index.part.json', 'ngram.safetensors.index.json'],
                                           expected_spec)
            write(folder / 'model.safetensors.index.json', {'metadata': {'total_size': candidate['total_size']},
                  'weight_map': candidate['weight_map']})
            processor.save_pretrained(folder)
            for path in Path(args.model).iterdir():
                if path.is_file() and (path.suffix == '.py' or path.name in (
                        'config.json', 'generation_config.json', 'tiktoken.model')):
                    shutil.copy2(path, folder / path.name)
            from transformers import Qwen4MoeForConditionalGeneration
            loaded, loading = Qwen4MoeForConditionalGeneration.from_pretrained(
                folder, dtype=torch.bfloat16, device_map={'': 'cpu'},
                local_files_only=True, trust_remote_code=False, attn_implementation='sdpa',
                output_loading_info=True)
            if any(loading.get(k) for k in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')):
                raise ValueError('Native CPU checkpoint reload has incomplete or mismatched state')
            if sum(p.numel() for p in loaded.parameters()) != identity['global_parameters']:
                raise ValueError('CPU checkpoint reload parameter coverage differs')
            if any(p.is_meta for p in loaded.parameters()):
                raise ValueError('Reloaded checkpoint still has unmaterialized model parameters')
            for name in identity['probe_parameter_names']:
                actual = loaded.get_parameter(name).detach().reshape(-1)[:128].cpu()
                expected = weights[name].to(dtype=torch.bfloat16).reshape(-1)[:128]
                if not torch.equal(actual, expected):
                    raise ValueError('Reloaded core probe differs: ' + name)
            if not torch.equal(loaded.get_parameter(identity['ngram_parameter']).detach()[:2], full_table[:2]):
                raise ValueError('Reloaded n-gram probe differs')
            for name, value in weights.items():
                if not value.is_floating_point() and not torch.equal(loaded.get_buffer(name), value):
                    raise ValueError('Reloaded persistent integer state differs: ' + name)
            del loaded
            verdict = {'step': step, 'full_model': True, 'includes_vision': True,
                       'all_parameters_trainable': True, 'cpu_reload_verified': True,
                       'resumable_training_state': False, 'completed_at': time.time(),
                       'weight_files_sha256': candidate['files_sha256']}
            write(folder / 'training_identity.json', {**identity, **verdict})
            write(folder / 'checkpoint_complete.json', verdict)
        except Exception as exc:
            error = exc
    collective_check(io_group, error, 'Final checkpoint export/reload failed')
    return verdict


def parser():
    p = argparse.ArgumentParser()
    p.add_argument('--project', type=Path, required=True)
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--expected-data-sha256', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--runtime', type=Path, required=True)
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--warmup-steps', type=int, default=76)
    p.add_argument('--max-seq-len', type=int, default=8192)
    p.add_argument('--epochs', type=int, default=1)
    p.add_argument('--global-batch', type=int, default=8)
    p.add_argument('--expected-updates', type=int, default=2515)
    p.add_argument('--ce-chunk-size', type=int, default=128)
    p.add_argument('--image-max-pixels', type=int, default=262144)
    return p


def main():
    args = parser().parse_args()
    plan = json.loads(args.plan.read_text())
    request_matches(plan, args)
    authorization(args.project, 'sft')
    if not launch_allowed(plan):
        print(json.dumps({'sft_started': False, 'reason': 'current_phase_plan_defers_sft',
                          'torch_loaded': 'torch' in sys.modules}), flush=True)
        return 2
    if CODE.name != plan['sft'].get('native_trainer', {}).get('code_commit'):
        raise ValueError('Bind this exact immutable training source in the phase plan')
    resource_gate(plan, args.plan)
    configure(args.runtime)
    import torch
    import torch.distributed as dist
    import transformers
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp import CPUOffload, MixedPrecision, ShardingStrategy
    from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        apply_activation_checkpointing, checkpoint_wrapper, CheckpointImpl)
    from transformers import AutoConfig, AutoProcessor, Qwen4MoeForConditionalGeneration
    from qwen4_pixel.core_weights import load_native_core
    from qwen4_pixel.ngram_checkpoint import inspect_layout, load_rows
    from qwen4_pixel.row_sharded_embedding import attach_row_shard, row_range
    from qwen4_pixel.row_shard_optimizer import RowShardCPUAdamW
    from qwen4_pixel.optimizer_coordinator import OptimizerStepCoordinator
    from qwen4_pixel.native_buffer_init import initialize_meta_rotary_buffers
    if transformers.__version__ != '5.26.0':
        raise ValueError('Native Transformers 5.26.0 required')
    rank, local, world = [int(os.environ[k]) for k in ('RANK', 'LOCAL_RANK', 'WORLD_SIZE')]
    if world != 8 or torch.cuda.device_count() != 8:
        raise ValueError('Exactly eight visible CUDA GPUs required')
    if sha(args.data) != args.expected_data_sha256:
        raise ValueError('Frozen training data changed')
    rows = [json.loads(line) for line in args.data.read_text().splitlines() if line.strip()]
    if len(rows) != 20120 or any('messages' in row for row in rows):
        raise ValueError('Expected unchanged source-only training observations')
    torch.cuda.set_device(local)
    device = torch.device('cuda', local)
    dist.init_process_group('nccl', device_id=device, timeout=timedelta(seconds=7200))
    row_group = dist.new_group(backend='nccl', timeout=timedelta(seconds=7200))
    control = dist.new_group(backend='gloo', timeout=timedelta(seconds=7200))
    io_group = dist.new_group(backend='gloo', timeout=timedelta(seconds=7200))
    random.seed(42)
    torch.manual_seed(42)
    error = None
    if rank == 0:
        try:
            if args.output.exists() and any(args.output.iterdir()):
                raise ValueError('Preserve the previous attempt; fresh SFT output required')
            args.output.mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            error = exc
    collective_check(control, error, 'SFT destination preflight failed')
    dist.barrier(group=control)
    audit = json.loads((args.plan.parent / plan['sft']['cpu_capacity_audit']['output'] / 'summary.json').read_text())
    spec = json.loads((args.plan.parent / plan['sft']['cpu_checkpoint_candidate_validation']['output'] /
                       'native_serialized_spec.json').read_text())
    ngram_name, ngram_shape = audit['native_ngram_parameter']['name'], audit['native_ngram_parameter']['shape']
    config = AutoConfig.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    config._attn_implementation = 'sdpa'
    config.use_cache = False
    with torch.device('meta'):
        native = Qwen4MoeForConditionalGeneration(config)
    initialize_meta_rotary_buffers(native)
    layout = inspect_layout(args.model, ngram_name, ngram_shape,
                            expected_model_id=plan['model_id'], expected_revision=plan['model_revision'])
    low, high = row_range(ngram_shape[0], world, rank)
    owner = attach_row_shard(native, ngram_name, load_rows(layout, low, high), group=row_group)
    error = None
    stage('native_core_loading_cpu', rank)
    try:
        load_native_core(native, args.model, spec, ngram_name, plan['model_id'], plan['model_revision'])
        native.tie_weights()
    except Exception as exc:
        error = exc
    collective_check(control, error, 'Native core weight loading failed')
    digest = hashlib.sha256()
    for scope in ('vision', 'language'):
        chosen = [(name, p) for name, p in native.named_parameters()
                  if name != ngram_name
                  and (('visual' in name or 'vision' in name) == (scope == 'vision'))][:2]
        if not chosen:
            raise ValueError('Missing CPU initialization probe: ' + scope)
        for name, parameter in chosen:
            digest.update(name.encode())
            digest.update(parameter.detach().reshape(-1)[:128].cpu().numpy().tobytes())
    fingerprints = [None] * world
    dist.all_gather_object(fingerprints, digest.hexdigest(), group=control)
    if len(set(fingerprints)) != 1:
        raise ValueError('Ranks loaded different native CPU core initialization')
    dist.barrier(group=control)
    stage('native_core_loaded', rank)
    owner.weight.data = owner.weight.data.to(device)
    native.requires_grad_(True)
    model = loss_model(native, args.ce_chunk_size)
    del native
    core_count = sum(p.numel() for p in model.parameters() if p is not owner.weight)
    expected_core_count = audit['native_parameter_elements'] - audit['native_ngram_parameter']['elements']
    if core_count != expected_core_count:
        raise ValueError('Native core parameter scope differs before FSDP wrapping')
    global_rows = torch.tensor(owner.weight.numel(), dtype=torch.int64)
    dist.all_reduce(global_rows, group=control)
    if core_count + int(global_rows) != audit['native_parameter_elements']:
        raise ValueError('Core and owned rows do not cover every native parameter')
    layer_types = {type(m) for m in model.modules()
                   if type(m).__name__.endswith(('DecoderLayer', 'VisionBlock'))}
    wrap_types = layer_types | {type(model.lm_head)} | {
        type(m) for m in model.modules() if type(m).__name__ == 'Qwen4MoeVisionModel'}
    if any(p.is_meta for p in model.parameters()) or any(b.is_meta for b in model.buffers()):
        raise ValueError('Every rank must preload all native state before FSDP')
    stage('fsdp_constructing', rank)
    model = FSDP(model, ignored_modules=[owner], device_id=device,
        auto_wrap_policy=functools.partial(transformer_auto_wrap_policy, transformer_layer_cls=wrap_types),
        sync_module_states=False, use_orig_params=False,
        cpu_offload=CPUOffload(offload_params=True), sharding_strategy=ShardingStrategy.FULL_SHARD,
        mixed_precision=MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.float32,
                                       buffer_dtype=torch.float32), limit_all_gathers=True,
        backward_prefetch=None, forward_prefetch=False)
    stage('fsdp_constructed', rank)
    apply_activation_checkpointing(model,
        checkpoint_wrapper_fn=functools.partial(checkpoint_wrapper, checkpoint_impl=CheckpointImpl.NO_REENTRANT),
        check_fn=lambda m: type(m) in layer_types)
    parameters = core_parameters(model, owner.weight)
    if any(p.dtype != torch.float32 or p.device.type != 'cpu' for p in parameters):
        raise ValueError('Core FP32 CPU master storage not verified')
    basic = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=.01, foreach=False)
    owned = RowShardCPUAdamW(owner.weight, lr=args.lr)
    optimizer = OptimizerStepCoordinator(basic, owned, core_layout='sharded', control_group=control)
    probes = {}
    for group in ('vision', 'language'):
        found = [(name, p) for name, p in model.named_parameters() if p is not owner.weight
                 and p.numel() and (('visual' in name or 'vision' in name) == (group == 'vision'))]
        probes[group] = [(p, p.detach().reshape(-1)[:128].clone()) for _, p in found[:2]]
    probe_names = [name for name in spec if name.endswith('.weight') and 'ngram_embedding' not in name][:4]
    identity = {'model_id': plan['model_id'], 'model_revision': plan['model_revision'],
        'method': 'native_full_parameter_sft', 'all_parameters_trainable': True, 'includes_vision': True,
        'ngram_parameter': ngram_name, 'ngram_rows_trainable': True,
        'global_parameters': audit['native_parameter_elements'], 'probe_parameter_names': probe_names,
        'dataset_rows': len(rows), 'data_sha256': args.expected_data_sha256,
        'world_size': world, 'global_batch': world, 'planned_epochs': 1, 'expected_updates': 2515,
        'code_commit': CODE.name, 'trainer_sha256': sha(__file__),
        'optimizer': 'FSDP CPU FP32 core AdamW and owned-row CPU FP32 AdamW',
        'lr': args.lr, 'warmup_steps': args.warmup_steps, 'max_seq_len': args.max_seq_len,
        'assistant_only_loss': True, 'checkpoint_optimizer_state': False, 'ready_at': time.time(),
        'gpu_first_forward_verified': None,
        'initialization': 'all_ranks_native_cpu_preload_no_gpu_broadcast'}
    write(args.output / f'model_ready_rank{rank}.json', identity)
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True, trust_remote_code=True)
    processor.image_processor.size = {'shortest_edge': args.image_max_pixels,
                                     'longest_edge': args.image_max_pixels}
    order = list(range(len(rows)))
    random.Random(42).shuffle(order)
    started, tokens = time.time(), 0
    model.train()
    for offset in range(args.expected_updates):
        current_plan = json.loads(args.plan.read_text())
        authorization(args.project, 'sft')
        request_matches(current_plan, args)
        if not launch_allowed(current_plan):
            raise RuntimeError('Current phase plan no longer authorizes SFT execution')
        error, batch = None, None
        try:
            batch = encode(processor, rows[order[offset * world + rank]], supervised=True,
                           max_length=args.max_seq_len)
        except Exception as exc:
            error = exc
        collective_check(control, error, 'Frozen row encoding failed')
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        if offset == 0:
            stage('first_forward_begin', rank)
        loss = model(**batch)
        error = None if loss.device.type == 'cuda' and torch.isfinite(loss) else ValueError('Invalid CUDA loss')
        collective_check(control, error, 'Native model forward failed')
        if offset == 0:
            stage('first_backward_begin', rank)
        loss.backward()
        step = offset + 1
        lr = args.lr * min(1., step / args.warmup_steps) * (
            .1 + .9 * .5 * (1 + math.cos(math.pi * step / args.expected_updates)))
        for group in basic.param_groups:
            group['lr'] = lr
        owned.lr = lr
        if offset == 0:
            stage('first_optimizer_begin', rank)
        update = optimizer.step()
        if step == 1:
            deltas = [sum(float((p.detach().reshape(-1)[:128] - before).abs().sum())
                          for p, before in probes[group]) for group in ('vision', 'language')]
            evidence = torch.tensor([*deltas, update['owned_master_delta_l1'],
                                     sum(len(v) for v in probes.values())], dtype=torch.float64)
            dist.all_reduce(evidence, group=control)
            if not torch.isfinite(evidence).all() or not (evidence[:3] > 0).all():
                raise RuntimeError('First FP32 vision/language/ngram update not verified')
            if rank == 0:
                write(args.output / 'gradient_check.json', {'step': 1, 'optimizer_step_applied': True,
                    'all_parameters_trainable': True, 'full_parameter_scope': True,
                    'vision_master_delta_l1': float(evidence[0]),
                    'language_master_delta_l1': float(evidence[1]),
                    'ngram_master_delta_l1': float(evidence[2]), 'gpu_first_forward_verified': True})
            probes.clear()
        values = torch.tensor([float(loss.detach()), int(batch['labels'].ne(-100).sum())], dtype=torch.float64)
        dist.all_reduce(values, group=control)
        tokens += int(values[1])
        record = {'step': step, 'dataset_passes': step * world / len(rows), 'loss': float(values[0] / world),
                  'lr': lr, 'supervised_tokens': tokens, 'global_gradient_norm': update['global_gradient_norm'],
                  'optimizer_step_applied': True, 'elapsed_seconds': time.time() - started,
                  'peak_gpu_gib': torch.cuda.max_memory_allocated() / 2**30, 'recorded_at': time.time()}
        if rank == 0:
            with (args.output / 'metrics.jsonl').open('a') as stream:
                stream.write(json.dumps(record) + '\n')
            write(args.output / 'state.json', record)
            print(json.dumps(record), flush=True)
        optimizer.zero_grad()
        del loss, batch
    checkpoint = final_checkpoint(model, owner, processor, args, identity, spec,
                                  args.expected_updates, rank, io_group)
    if rank == 0:
        write(args.output / 'summary.json', {**identity, 'completed': True,
              'optimizer_updates': args.expected_updates, 'complete_checkpoint_verified': checkpoint is not None,
              'completed_at': time.time()})
    dist.destroy_process_group()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
