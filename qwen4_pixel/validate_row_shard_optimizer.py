"""CPU AdamW equivalence and an eight-rank synthetic row-owned update.

No pretrained Qwen4 weights, CUDA execution, model calls, or SFT are performed.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import time

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))


def local_equivalence():
    import torch
    from qwen4_pixel.row_shard_optimizer import RowShardCPUAdamW
    torch.set_num_threads(1)
    records = []
    for dtype in (torch.float32, torch.bfloat16):
        for chunk in (1, 7, 29):
            torch.manual_seed(812)
            weight = torch.nn.Parameter(torch.randn(17, 3).to(dtype))
            reference = torch.nn.Parameter(weight.detach().float().clone())
            owned = RowShardCPUAdamW(weight, lr=1e-4, chunk_elements=chunk)
            dense = torch.optim.AdamW([reference], lr=1e-4, foreach=False)
            max_error = 0.
            for step in range(6):
                gradient = (torch.zeros_like(weight) if step == 2 else torch.randn_like(weight))
                scale = .25 if step == 4 else 1.
                owned.lr = dense.param_groups[0]['lr'] = 1e-4 / (1 + step)
                weight.grad = gradient
                reference.grad = gradient.float() * scale
                expected_norm = float(gradient.double().square().sum())
                assert abs(owned.gradient_norm_squared() - expected_norm) < 1e-8
                dense.step()
                result = owned.step(gradient_scale=scale)
                error = float((owned.master - reference.detach()).abs().max())
                max_error = max(max_error, error)
                assert error < 3e-7, (dtype, chunk, step, error)
                assert torch.allclose(weight.float(), reference.detach().to(dtype).float(), atol=3e-7, rtol=0)
                assert result['step'] == step + 1 and result['owned_master_delta_l1'] > 0
            saved = [v.clone() for v in (owned.master, owned.exp_avg, owned.exp_avg_sq)]
            previous_step = owned.step_count
            owned.zero_grad()
            try:
                owned.step()
            except ValueError:
                pass
            else:
                raise AssertionError('Missing gradient was silently accepted')
            weight.grad = torch.zeros_like(weight)
            weight.grad.reshape(-1)[-1] = float('nan')
            try:
                owned.step()
            except FloatingPointError:
                pass
            else:
                raise AssertionError('A later nonfinite chunk was silently accepted')
            assert previous_step == owned.step_count
            assert all(torch.equal(before, after) for before, after in
                       zip(saved, (owned.master, owned.exp_avg, owned.exp_avg_sq)))
            records.append({'dtype': str(dtype), 'chunk_elements': chunk, 'updates': 6,
                            'max_master_error': max_error,
                            'missing_gradient_rejected': True,
                            'nonfinite_late_chunk_rejected_before_mutation': True})
    return records


def worker(rank, world, url, output):
    import torch
    import torch.distributed as dist
    from torch.nn import functional as F
    from qwen4_pixel.row_sharded_embedding import RowShardedEmbedding, row_range
    from qwen4_pixel.row_shard_optimizer import RowShardCPUAdamW
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=url, rank=rank, world_size=world)
    group = dist.new_group(backend='gloo')
    torch.manual_seed(491)
    original = torch.randn(53, 5)
    start, end = row_range(len(original), world, rank)
    component = RowShardedEmbedding(53, 5, original[start:end].clone(), group=group)
    owned = RowShardCPUAdamW(component.weight, lr=1e-4, chunk_elements=11)
    dense = torch.nn.Parameter(original.clone())
    reference = torch.optim.AdamW([dense], lr=1e-4, foreach=False)
    max_gradient_error, max_weight_error = 0., 0.
    for step in range(4):
        owned.zero_grad()
        reference.zero_grad()
        # Repeated IDs, unequal owner sizes and changing request lengths.
        ids = torch.tensor([(rank * 7 + step + i // 2) % 53
                            for i in range(rank + 3)], dtype=torch.long)
        values = component(ids)
        (values.square().mean() * (rank + 1)).backward()
        for source in range(world):
            ref_ids = torch.tensor([(source * 7 + step + i // 2) % 53
                                    for i in range(source + 3)], dtype=torch.long)
            (F.embedding(ref_ids, dense).square().mean() * (source + 1) / world).backward()
        error = float((component.weight.grad - dense.grad[start:end]).abs().max())
        max_gradient_error = max(max_gradient_error, error)
        assert error < 5e-7, (rank, step, 'gradient', error)
        scale = .5 if step == 2 else 1.
        dense.grad.mul_(scale)
        reference.step()
        result = owned.step(gradient_scale=scale)
        error = float((owned.master - dense.detach()[start:end]).abs().max())
        max_weight_error = max(max_weight_error, error)
        assert error < 5e-7, (rank, step, 'master', error)
        assert result['optimizer_step_applied']
    full = component.gather_full_weight_cpu(export_group=group, chunk_rows=3)
    if rank == 0:
        assert torch.allclose(full, dense.detach(), atol=5e-7, rtol=0)
    report = {'rank': rank, 'rows': end - start, 'updates': 4,
              'max_gradient_error': max_gradient_error, 'max_master_error': max_weight_error,
              'averaged_once_matches_dense_reference': True,
              'cpu_reassembly_matches_reference': True if rank == 0 else None}
    (Path(output) / f'rank{rank}.json').write_text(json.dumps(report, indent=2) + '\n')
    dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--code-commit', required=True)
    args = parser.parse_args()
    if len(args.code_commit) != 40 or any(c not in '0123456789abcdef' for c in args.code_commit):
        raise ValueError('Bind a full fixed code commit')
    if not args.output.resolve().is_relative_to(Path('/mnt/bn')) or args.output.exists():
        raise ValueError('A fresh cloud output directory is required')
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    import torch.multiprocessing as mp
    started = time.time()
    args.output.mkdir(parents=True)
    local = local_equivalence()
    with socket.socket() as listener:
        listener.bind(('127.0.0.1', 0))
        port = listener.getsockname()[1]
    mp.spawn(worker, args=(8, f'tcp://127.0.0.1:{port}', str(args.output)), nprocs=8, join=True)
    ranks = [json.loads((args.output / f'rank{rank}.json').read_text()) for rank in range(8)]
    out = {'passed': True, 'scope': 'Synthetic CPU row-owned AdamW only; not the full GPU trainer',
           'code_commit': args.code_commit, 'world_size': 8, 'rank_reports': len(ranks),
           'local_cases': local, 'distributed_updates': 4,
           'max_gradient_error': max(r['max_gradient_error'] for r in ranks),
           'max_master_error': max(r['max_master_error'] for r in ranks),
           'component_sha256': hashlib.sha256((CODE / 'qwen4_pixel/row_shard_optimizer.py').read_bytes()).hexdigest(),
           'validator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           'pretrained_weights_loaded': False, 'benchmark_calls': 0,
           'sft_launched': False, 'full_gpu_runtime_integration_verified': False,
           'gpu_parameter_update_verified': None, 'elapsed_seconds': time.time() - started}
    (args.output / 'summary.json').write_text(json.dumps(out, indent=2) + '\n')
    (args.output / 'REPORT.md').write_text(
        '# Qwen4 行分片优化器 CPU 验证\n\n'
        f'代码：`{args.code_commit}`。6 组 FP32/BF16 与分块大小组合，各 6 次 AdamW 更新；'
        '8 个 CPU rank 的行分片查表、梯度平均、4 次更新与 CPU 权重重组通过。\n\n'
        f'最大梯度误差 {out["max_gradient_error"]}，最大 FP32 master 误差 {out["max_master_error"]}。\n\n'
        '缺失梯度及最后一个分块的 NaN 均在参数和状态更新前拒绝。\n\n'
        '本次仅验证小型合成张量。没有读取 Qwen4 权重，没有 CUDA 执行、模型调用、SFT 或完整 checkpoint；'
        '核心 FSDP/ZeRO 排除、全局梯度裁剪、跨 rank 失败协调及实际 GPU 内存仍待训练器集成。\n')
    print(json.dumps(out, indent=2), flush=True)


if __name__ == '__main__':
    main()
