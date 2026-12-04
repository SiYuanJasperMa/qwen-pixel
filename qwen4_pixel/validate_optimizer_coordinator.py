"""Eight CPU ranks: joint clipping/update parity and coordinated rejection.

Uses small synthetic core tensors and row-owned embeddings. No native Qwen4
model, pretrained tensor payload, GPU execution or benchmark call is made.
"""
import argparse
import copy
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import time

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))


def worker(rank, world, url, output):
    import torch
    import torch.distributed as dist
    from torch.nn import functional as F
    from qwen4_pixel.optimizer_coordinator import OptimizerStepCoordinator
    from qwen4_pixel.row_sharded_embedding import RowShardedEmbedding, row_range
    from qwen4_pixel.row_shard_optimizer import RowShardCPUAdamW
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=url, rank=rank, world_size=world,
                            timeout=timedelta(seconds=180))
    row_group = dist.new_group(backend='gloo')
    control = dist.new_group(backend='gloo')
    reports = []
    for layout in ('replicated', 'sharded'):
        torch.manual_seed(243)
        dense_rows = torch.nn.Parameter(torch.randn(53, 3))
        full_core = [torch.nn.Parameter(torch.randn(7, 3)),
                     torch.nn.Parameter(torch.randn(13, 2))]
        start, end = row_range(53, world, rank)
        table = RowShardedEmbedding(53, 3, dense_rows.detach()[start:end].clone(),
                                   group=row_group)
        ranges = [(0, len(p)) if layout == 'replicated' else row_range(len(p), world, rank)
                  for p in full_core]
        local_core = [torch.nn.Parameter(p.detach()[a:b].clone())
                      for p, (a, b) in zip(full_core, ranges)]
        core_opt = torch.optim.AdamW(local_core, lr=1e-4, foreach=False)
        owned = RowShardCPUAdamW(table.weight, lr=1e-4, chunk_elements=7)
        coordinator = OptimizerStepCoordinator(core_opt, owned, core_layout=layout,
                                               control_group=control, max_grad_norm=.25,
                                               chunk_elements=5)
        reference = torch.optim.AdamW([*full_core, dense_rows], lr=1e-4, foreach=False)
        max_norm_error, max_weight_error = 0., 0.
        for step in range(3):
            coordinator.zero_grad()
            reference.zero_grad(set_to_none=True)
            ids = torch.tensor([(rank * 5 + step + i // 2) % 53
                                for i in range(rank + 3)])
            loss = table(ids).square().mean() * (rank + 1)
            if layout == 'replicated':
                loss = loss + local_core[0].square().mean() * (rank + 2)
                loss = loss + local_core[1].sin().mean() * (rank + 3)
            loss.backward()
            for source in range(world):
                ref_ids = torch.tensor([(source * 5 + step + i // 2) % 53
                                        for i in range(source + 3)])
                ref_loss = F.embedding(ref_ids, dense_rows).square().mean() * (source + 1)
                ref_loss = ref_loss + full_core[0].square().mean() * (source + 2)
                ref_loss = ref_loss + full_core[1].sin().mean() * (source + 3)
                (ref_loss / world).backward()
            for parameter, reference_parameter, (a, b) in zip(local_core, full_core, ranges):
                if layout == 'replicated':
                    dist.all_reduce(parameter.grad, group=control)
                    parameter.grad.div_(world)
                else:
                    # Explicitly unique core partitions emulate the optimizer
                    # boundary after FSDP; no synthetic FSDP model is claimed.
                    parameter.grad = reference_parameter.grad[a:b].clone()
            norm = float(torch.stack([p.grad.double().square().sum()
                                      for p in [*full_core, dense_rows]]).sum().sqrt())
            scale = min(1., .25 / (norm + 1e-6))
            for parameter in [*full_core, dense_rows]:
                parameter.grad.mul_(scale)
            reference.step()
            result = coordinator.step()
            norm_error = abs(result['global_gradient_norm'] - norm)
            max_norm_error = max(max_norm_error, norm_error)
            assert norm_error < 2e-6, (rank, layout, step, norm_error)
            errors = [float((owned.master - dense_rows.detach()[start:end]).abs().max())]
            errors.extend(float((p - q.detach()[a:b]).abs().max()) if p.numel() else 0.
                          for p, q, (a, b) in zip(local_core, full_core, ranges))
            max_weight_error = max(max_weight_error, *errors)
            assert max(errors) < 4e-7, (rank, layout, step, errors)
            assert result['coordinated_step'] == step + 1
            assert not result['owned_gradients_reaveraged']
        rejected = []
        for failure in ('one_rank_row_nan', 'one_rank_missing_row_gradient',
                        'one_rank_core_inf', 'one_rank_lr_mismatch'):
            for p in local_core:
                p.grad = torch.ones_like(p)
            table.weight.grad = torch.ones_like(table.weight)
            core_before = [p.detach().clone() for p in local_core]
            owned_before = [v.clone() for v in (table.weight, owned.master,
                                               owned.exp_avg, owned.exp_avg_sq)]
            state_before = {parameter: copy.deepcopy(state)
                            for parameter, state in core_opt.state.items()}
            counter = coordinator.step_count
            if failure == 'one_rank_row_nan' and rank == 3:
                table.weight.grad.reshape(-1)[-1] = float('nan')
            if failure == 'one_rank_missing_row_gradient' and rank == 4:
                table.weight.grad = None
            if failure == 'one_rank_core_inf' and rank == 1:
                local_core[1].grad.reshape(-1)[-1] = float('inf')
            if failure == 'one_rank_lr_mismatch' and rank == 2:
                core_opt.param_groups[0]['lr'] = owned.lr = 2e-4
            try:
                coordinator.step()
            except RuntimeError:
                rejected.append(failure)
            else:
                raise AssertionError(('Expected coordinated rejection', rank, layout, failure))
            core_opt.param_groups[0]['lr'] = owned.lr = 1e-4
            assert counter == coordinator.step_count == owned.step_count
            assert all(torch.equal(a, b) for a, b in zip(core_before, local_core))
            assert all(torch.equal(a, b) for a, b in zip(owned_before,
                       (table.weight, owned.master, owned.exp_avg, owned.exp_avg_sq)))
            for parameter, before in state_before.items():
                for key, value in before.items():
                    actual = core_opt.state[parameter][key]
                    assert torch.equal(value, actual) if torch.is_tensor(value) else value == actual
        reports.append({'layout': layout, 'synthetic_updates': 3,
                        'max_global_norm_error': max_norm_error,
                        'max_parameter_error': max_weight_error,
                        'coordinated_rejections_without_optimizer_mutation': rejected,
                        'has_real_empty_core_shard': any(p.numel() == 0 for p in local_core)})
    record = {'rank': rank, 'passed': True, 'layouts': reports,
              'gpu_initialized': torch.cuda.is_initialized()}
    assert record['gpu_initialized'] is False
    (Path(output) / f'rank_{rank}.json').write_text(json.dumps(record, indent=2) + '\n')
    dist.barrier(group=control)
    dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--runtime', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or not args.output.resolve().is_relative_to(Path('/mnt/bn')):
        raise ValueError('Require a fresh cloud output')
    if len(CODE.name) != 40 or any(c not in '0123456789abcdef' for c in CODE.name):
        raise ValueError('Run the pinned immutable release')
    from qwen4_pixel.io import configure
    os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                      GLOO_SOCKET_IFNAME='lo')
    configure(args.runtime)
    plan = json.loads(args.plan.read_text())
    args.output.mkdir(parents=True)
    with socket.socket() as listener:
        listener.bind(('127.0.0.1', 0))
        port = listener.getsockname()[1]
    import torch.multiprocessing as mp
    started = time.time()
    mp.spawn(worker, args=(8, f'tcp://127.0.0.1:{port}', str(args.output)), nprocs=8, join=True)
    ranks = [json.loads((args.output / f'rank_{i}.json').read_text()) for i in range(8)]
    assert all(r['passed'] and not r['gpu_initialized'] for r in ranks)
    cases = [case for r in ranks for case in r['layouts']]
    summary = {'passed': True, 'scope': 'CPU optimizer-boundary integration only',
               'code_commit': CODE.name, 'model_id': plan['model_id'],
               'model_revision': plan['model_revision'], 'world_size': 8,
               'rank_reports': len(ranks), 'core_layouts': ['replicated', 'sharded'],
               'synthetic_updates_per_layout': 3,
               'max_global_norm_error': max(c['max_global_norm_error'] for c in cases),
               'max_parameter_error': max(c['max_parameter_error'] for c in cases),
               'rejection_cases_per_layout': 4,
               'all_rank_preflight_before_optimizer_mutation_verified': True,
               'full_qwen4_trainer_integrated': False, 'pretrained_weights_loaded': False,
               'native_qwen4_forward_calls': 0, 'benchmark_calls': 0, 'sft_launched': False,
               'gpu_parameter_update_verified': None, 'full_model_checkpoint_verified': False,
               'coordinator_sha256': hashlib.sha256((CODE / 'qwen4_pixel/optimizer_coordinator.py').read_bytes()).hexdigest(),
               'validator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'elapsed_seconds': time.time() - started}
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    (args.output / 'REPORT.md').write_text(
        '# Qwen4 核心模型与行分片优化器协调 CPU 验证\n\n'
        f'固定代码：`{CODE.name}`。8 个 CPU rank，复制和独占分片两种核心梯度布局，'
        '各 3 次合成更新。联合全局梯度范数与裁剪后的 AdamW 更新和稠密参考对齐。\n\n'
        f'最大范数误差 {summary["max_global_norm_error"]}；最大参数误差 '
        f'{summary["max_parameter_error"]}。每种布局分别注入单 rank 行梯度 NaN、'
        '缺失行梯度、核心梯度 Inf 和跨 rank 学习率不一致，全部 rank 在优化器状态改变前拒绝。\n\n'
        '独占核心分片是优化器输入边界的合成仿真，未构造真实 FSDP 或 Qwen4 模型。'
        '本次没有加载预训练权重、执行 CUDA、调用 benchmark、启动 SFT 或导出完整 checkpoint。'
        '运行时错误在优化器开始后可能造成部分更新，必须停止并保留失败记录，不能计为完成步。\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
