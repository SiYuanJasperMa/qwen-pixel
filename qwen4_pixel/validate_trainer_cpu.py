"""Validate the assembled trainer's CPU boundaries; never start GPU SFT."""
import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))


def loss_and_loader_checks():
    import torch
    import torch.nn.functional as F
    from qwen4_pixel.train_owned_fsdp import assistant_loss
    from qwen4_pixel.core_weights import assign_core_state
    torch.set_num_threads(1)
    torch.manual_seed(18)
    x, w = torch.randn(1, 9, 5), torch.randn(11, 5)
    labels = torch.tensor([[-100, -100, -100, 2, 3, 4, 5, 6, 7]])
    cases = []
    for chunk in (1, 4, 128):
        hidden, weight = x.clone().requires_grad_(), w.clone().requires_grad_()
        reference_hidden, reference_weight = x.clone().requires_grad_(), w.clone().requires_grad_()
        actual = assistant_loss(hidden, weight, labels, chunk)
        expected = F.cross_entropy(F.linear(reference_hidden[:, :-1], reference_weight).reshape(-1, 11),
                                   labels[:, 1:].reshape(-1), ignore_index=-100)
        actual.backward()
        expected.backward()
        loss_error = float((actual.detach() - expected.detach()).abs())
        gradient_error = max(float((a - b).abs().max()) for a, b in
                             ((hidden.grad, reference_hidden.grad), (weight.grad, reference_weight.grad)))
        assert loss_error < 2e-6 and gradient_error < 5e-7
        cases.append({'chunk': chunk, 'loss_error': loss_error, 'gradient_error': gradient_error})
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(2, 3, bias=False, device='meta')
            self.ngram = torch.nn.Embedding(7, 2, device='meta')
            self.register_buffer('offsets', torch.empty(2, dtype=torch.int64, device='meta'))
            self.register_buffer('generated', torch.tensor([1., .1]), persistent=False)
    values = {'linear.weight': torch.randn(3, 2, dtype=torch.bfloat16),
              'offsets': torch.tensor([3, 9], dtype=torch.int64)}
    rejected = []
    for name, bad in [
        ('missing_core_state', {'linear.weight': values['linear.weight']}),
        ('extra_core_state', {**values, 'extra': torch.ones(1)}),
        ('wrong_shape', {**values, 'linear.weight': torch.ones(2, 3)}),
        ('wrong_integer_dtype', {**values, 'offsets': torch.ones(2)})]:
        model = Tiny()
        try:
            assign_core_state(model, bad, 'ngram.weight')
        except ValueError:
            rejected.append(name)
        else:
            raise AssertionError('Bad core state was accepted: ' + name)
        assert model.linear.weight.is_meta and model.offsets.is_meta
    model = Tiny()
    owner = model.ngram.weight
    assign_core_state(model, values, 'ngram.weight')
    assert model.ngram.weight is owner and owner.is_meta
    assert model.linear.weight.dtype == torch.float32
    assert torch.equal(model.linear.weight, values['linear.weight'].float())
    assert torch.equal(model.offsets, values['offsets'])
    assert torch.equal(model.generated, torch.tensor([1., .1]))
    return {'assistant_loss_cases': cases, 'synthetic_core_load_passed': True,
            'core_rejections_before_assignment': rejected}


def worker(rank, world, port, plan_file, output):
    import torch
    import torch.distributed as dist
    from transformers import AutoConfig, Qwen4MoeForConditionalGeneration
    from qwen4_pixel.row_sharded_embedding import attach_row_shard, row_range
    from qwen4_pixel.native_buffer_init import initialize_meta_rotary_buffers
    from qwen4_pixel.train_owned_fsdp import loss_model, core_parameters
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=f'tcp://127.0.0.1:{port}', rank=rank,
                            world_size=world, timeout=timedelta(seconds=240))
    root = Path(plan_file).parent
    plan = json.loads(Path(plan_file).read_text())
    audit = json.loads((root / plan['sft']['cpu_capacity_audit']['output'] / 'summary.json').read_text())
    config = AutoConfig.from_pretrained(root / plan['model_directory'], local_files_only=True,
                                       trust_remote_code=False)
    config._attn_implementation = 'sdpa'
    with torch.device('meta'):
        native = Qwen4MoeForConditionalGeneration(config)
    initialize_meta_rotary_buffers(native)
    name = audit['native_ngram_parameter']['name']
    old = native.get_parameter(name)
    start, end = row_range(old.shape[0], world, rank)
    owner = attach_row_shard(native, name, torch.empty((end - start, old.shape[1]), device='meta'))
    before = {k: (list(v.shape), str(v.dtype)) for k, v in native.state_dict().items()}
    model = loss_model(native, 128)
    after = {k: (list(v.shape), str(v.dtype)) for k, v in model.state_dict().items()}
    assert before == after
    core = core_parameters(model, owner.weight)
    assert owner.weight not in {p for p in core}
    assert all(p.requires_grad and p.is_meta for p in model.parameters())
    global_rows = torch.tensor(owner.weight.numel(), dtype=torch.int64)
    dist.all_reduce(global_rows)
    total = sum(p.numel() for p in core) + int(global_rows)
    assert total == audit['native_parameter_elements']
    vision = sum(p.numel() for n, p in model.named_parameters() if 'visual' in n or 'vision' in n)
    assert vision == audit['native_vision_parameter_elements']
    kinds = {type(m).__name__ for m in model.modules()
             if type(m).__name__.endswith(('DecoderLayer', 'VisionBlock'))}
    assert any(k.endswith('DecoderLayer') for k in kinds) and any(k.endswith('VisionBlock') for k in kinds)
    assert not torch.cuda.is_initialized()
    record = {'rank': rank, 'passed': True, 'global_parameters': total,
              'vision_parameters': vision, 'saved_state_names_shapes_preserved': True,
              'owned_rows_excluded_from_core_optimizer': True, 'activation_checkpoint_classes': sorted(kinds),
              'all_parameters_remain_meta': True, 'native_model_forward_calls': 0,
              'fsdp_constructed': False, 'gpu_initialized': False}
    (Path(output) / f'rank_{rank}.json').write_text(json.dumps(record, indent=2) + '\n')
    dist.barrier()
    dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--runtime', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists() or not args.output.resolve().is_relative_to(Path('/mnt/bn')):
        raise ValueError('Use a fresh cloud verification output')
    if len(CODE.name) != 40 or any(c not in '0123456789abcdef' for c in CODE.name):
        raise ValueError('Use the immutable source release')
    os.environ.update(CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1',
                      OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', GLOO_SOCKET_IFNAME='lo',
                      HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    from qwen4_pixel.io import configure, sha
    configure(args.runtime)
    plan = json.loads(args.plan.read_text())
    if plan['sft']['automatically_launch'] is not False:
        raise ValueError('This CPU guard check is for the current deferred phase only')
    root = args.plan.resolve().parent
    command = [sys.executable, str(CODE / 'qwen4_pixel/train_owned_fsdp.py'),
               '--project', str(root.parents[2]), '--plan', str(args.plan),
               '--model', str(root / plan['model_directory']), '--data', plan['sft']['data_file'],
               '--expected-data-sha256', plan['sft']['data_sha256'],
               '--output', str(root / plan['sft_output']), '--runtime', str(args.runtime)]
    guard = subprocess.run(command, capture_output=True, text=True, timeout=30)
    record = json.loads(guard.stdout)
    assert guard.returncode == 2 and record['sft_started'] is False and record['torch_loaded'] is False
    started = time.time()
    args.output.mkdir(parents=True)
    checks = loss_and_loader_checks()
    with socket.socket() as listener:
        listener.bind(('127.0.0.1', 0))
        port = listener.getsockname()[1]
    import torch.multiprocessing as mp
    mp.spawn(worker, args=(8, port, str(args.plan), str(args.output)), nprocs=8, join=True)
    ranks = [json.loads((args.output / f'rank_{i}.json').read_text()) for i in range(8)]
    assert all(r['passed'] for r in ranks)
    summary = {'passed': True, 'scope': 'Assembled trainer CPU boundaries and native meta structure only',
               'code_commit': CODE.name, 'model_id': plan['model_id'], 'model_revision': plan['model_revision'],
               'source_entrypoint_assembled': True, 'deferred_launch_guard_before_torch_verified': True,
               'guard_result': record, **checks, 'world_size': 8, 'rank_reports': len(ranks),
               'native_meta_wrapper_scope_verified': True, 'pretrained_weights_loaded': False,
               'native_model_forward_calls': 0, 'fsdp_constructed': False, 'sft_launched': False,
               'gpu_parameter_update_verified': None, 'complete_checkpoint_verified': False,
               'native_gpu_runtime_integration_verified': False, 'benchmark_calls': 0,
               'trainer_sha256': sha(CODE / 'qwen4_pixel/train_owned_fsdp.py'),
               'loader_sha256': sha(CODE / 'qwen4_pixel/core_weights.py'),
               'validator_sha256': sha(__file__), 'elapsed_seconds': time.time() - started}
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    (args.output / 'REPORT.md').write_text(
        '# Qwen4 全参数训练入口的 CPU 接入验证\n\n'
        f'固定代码：`{CODE.name}`。训练入口已连接核心权重加载、独立 n-gram 行分片、'
        'FSDP 核心参数、联合裁剪、单轮更新与完整 checkpoint 导出/回读。\n\n'
        '实际 CPU 验证覆盖 assistant-only 分块 CE 与完整 logits 的 loss/梯度对照、'
        '小型合成核心权重的 FP32 加载及整数状态保持、4 类坏输入拒绝，以及 8 个原生 meta rank '
        '的模型/视觉参数覆盖和保存键保持。当前暂缓计划在导入 torch 前阻止训练入口启动。\n\n'
        '这些检查没有加载预训练张量、构造真实 FSDP、执行原生模型 forward、运行 CUDA、'
        '更新 SFT 参数或保存完整 checkpoint。实际 GPU 接入与完整一轮结果仍待验收。\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
