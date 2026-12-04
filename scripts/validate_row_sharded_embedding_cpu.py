"""Eight CPU ranks versus native dense PyTorch; no Qwen model or benchmark call."""
import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import socket
import sys
import time

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from qwen4_pixel.io import configure, sha, write


def scenario(torch, kind, rank, world, rows):
    if kind == 'uneven_repeated_multidimensional':
        values = [0, rows - 1, rank % rows, (rank * 33) % rows, 33, 32] * 2
        return torch.tensor(values).reshape(2, 3, 2)
    if kind == 'empty_requestors_single_owner':
        return torch.zeros((0 if rank % 3 == 0 else rank + 1, 2), dtype=torch.long)
    return torch.tensor([(rank + i) % rows for i in range(rank % 3)], dtype=torch.long)


def worker(rank, world, port, output):
    import torch
    import torch.distributed as dist
    from torch.nn import functional as F
    from qwen4_pixel.row_sharded_embedding import RowShardedEmbedding, row_range
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=f'tcp://127.0.0.1:{port}',
                            rank=rank, world_size=world, timeout=timedelta(seconds=180))
    cases = []
    for kind, rows in [('uneven_repeated_multidimensional', 257),
                       ('empty_requestors_single_owner', 257),
                       ('empty_owners_and_requestors', 3)]:
        dim = 16
        original = torch.arange(rows * dim, dtype=torch.float64).reshape(rows, dim) / 1000
        start, end = row_range(rows, world, rank)
        module = RowShardedEmbedding(rows, dim, original[start:end].clone())
        core = (torch.arange(dim * dim, dtype=torch.float64).reshape(dim, dim) / 500).requires_grad_()
        ids = scenario(torch, kind, rank, world, rows)
        values = module(ids)
        assert torch.equal(values, F.embedding(ids, original))
        coeff = torch.arange(values.numel(), dtype=torch.float64).reshape(values.shape) / 100 + rank + 1
        loss = ((values @ core) * coeff).sum()
        loss.backward()
        dist.all_reduce(core.grad)
        core.grad.div_(world)
        dense = original.clone().requires_grad_()
        dense_core = core.detach().clone().requires_grad_()
        reference = dense.sum() * 0 + dense_core.sum() * 0
        for source_rank in range(world):
            source_ids = scenario(torch, kind, source_rank, world, rows)
            source_values = F.embedding(source_ids, dense)
            source_coeff = torch.arange(source_values.numel(), dtype=torch.float64).reshape(source_values.shape) / 100 + source_rank + 1
            reference = reference + ((source_values @ dense_core) * source_coeff).sum() / world
        reference.backward()
        assert module.weight.grad is not None
        expected = dense.grad[start:end]
        assert torch.allclose(module.weight.grad, expected, atol=1e-10, rtol=1e-10)
        assert torch.allclose(core.grad, dense_core.grad, atol=1e-10, rtol=1e-10)
        error = (module.weight.grad - expected).abs().max().item() if expected.numel() else 0.
        full = module.gather_full_weight_cpu(chunk_rows=11)
        if rank == 0:
            assert torch.equal(full, original)
        dist.barrier()
        cases.append({'name': kind, 'global_rows': rows, 'local_rows': end - start,
                      'requests': ids.numel(), 'forward_equal': True,
                      'embedding_gradient_equal': True, 'core_gradient_equal': True,
                      'max_embedding_gradient_error': error, 'cpu_weight_reassembly_equal': True})
    ids = torch.tensor([3 if rank == 0 else 0], dtype=torch.long)
    caught = False
    try:
        module(ids)
    except IndexError:
        caught = True
    assert caught
    cases.append({'name': 'invalid_index_rejected_on_all_ranks', 'passed': True})
    assert not torch.cuda.is_initialized()
    write(Path(output) / f'rank_{rank}.json', {'rank': rank, 'cases': cases,
          'cpu_only': True, 'cuda_initialized': False})
    dist.barrier()
    dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--runtime', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise ValueError('Use fresh validation evidence')
    os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                      GLOO_SOCKET_IFNAME='lo', PYTHONDONTWRITEBYTECODE='1')
    configure(args.runtime)
    args.output.mkdir(parents=True)
    with socket.socket() as listener:
        listener.bind(('127.0.0.1', 0))
        port = listener.getsockname()[1]
    import torch.multiprocessing as mp
    started = time.time()
    mp.spawn(worker, args=(8, port, str(args.output)), nprocs=8, join=True)
    ranks = [json.loads((args.output / f'rank_{rank}.json').read_text()) for rank in range(8)]
    summary = {'passed': True, 'world_size': 8, 'rank_reports': len(ranks),
               'scenarios': 4, 'scope': 'synthetic CPU component regression against native dense embedding and core',
               'qwen_checkpoint_loaded': False, 'qwen_model_forward_calls': 0,
               'benchmark_calls': 0, 'sft_launched': False,
               'native_full_model_integrated': False, 'gpu_validation': None,
               'code_commit': CODE.name, 'elapsed_seconds': time.time() - started,
               'component_sha256': sha(CODE / 'qwen4_pixel/row_sharded_embedding.py'),
               'validator_sha256': sha(__file__),
               'max_embedding_gradient_error': max(c.get('max_embedding_gradient_error', 0.)
                   for rank in ranks for c in rank['cases'])}
    write(args.output / 'summary.json', summary)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
