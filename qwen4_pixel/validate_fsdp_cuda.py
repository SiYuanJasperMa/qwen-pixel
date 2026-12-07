"""Check eight-GPU FSDP communication/offload; never load Qwen weights."""
import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen4_pixel.io import write


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--width', type=int, default=4096)
    parser.add_argument('--cpu-preload-all-ranks', action='store_true')
    args = parser.parse_args()
    if not str(args.output.resolve()).startswith('/mnt/bn/'):
        raise ValueError('Use cloud output')
    import torch
    import torch.distributed as dist
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp import CPUOffload, MixedPrecision, ShardingStrategy
    rank, local, world = [int(os.environ[k]) for k in ('RANK', 'LOCAL_RANK', 'WORLD_SIZE')]
    if world != 8:
        raise ValueError('This check requires eight ranks')
    torch.cuda.set_device(local)
    device = torch.device('cuda', local)
    state = {'scope': 'synthetic CUDA FSDP communication and CPU offload only',
             'native_qwen4_weights_loaded': False, 'full_sft_update_verified': False,
             'rank': rank, 'world_size': world, 'torch': torch.__version__,
             'NCCL_CUMEM_ENABLE': os.environ.get('NCCL_CUMEM_ENABLE'),
             'cpu_preload_all_ranks': args.cpu_preload_all_ranks,
             'job_run_id': os.environ.get('MERLIN_JOB_ID'),
             'trial_id': os.environ.get('ARNOLD_TRIAL_ID')}
    def mark(stage, **values):
        state.update(stage=stage, at=time.time(), **values)
        write(args.output / f'rank{rank}.json', state)
        if rank == 0:
            print(json.dumps(state), flush=True)
    mark('cuda_initialized')
    dist.init_process_group('nccl', device_id=device, timeout=timedelta(seconds=90))
    control = dist.new_group(backend='gloo', timeout=timedelta(seconds=90))
    mark('distributed_initialized')
    torch.manual_seed(42)
    with torch.device('cpu' if args.cpu_preload_all_ranks or rank == 0 else 'meta'):
        model = torch.nn.Linear(args.width, args.width, bias=False)
    mark('fsdp_constructing')
    wrapped = FSDP(model, device_id=device, sync_module_states=not args.cpu_preload_all_ranks,
        param_init_fn=lambda module: module.to_empty(device=device, recurse=False),
        cpu_offload=CPUOffload(offload_params=True),
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        mixed_precision=MixedPrecision(param_dtype=torch.bfloat16,
                                       reduce_dtype=torch.float32,
                                       buffer_dtype=torch.float32))
    params = list(wrapped.parameters())
    if any(p.device.type != 'cpu' or p.dtype != torch.float32 for p in params):
        raise ValueError('CPU FP32 masters not established')
    mark('fsdp_constructed')
    before = [p.detach().clone() for p in params]
    optimizer = torch.optim.AdamW(params, lr=1e-4, foreach=False)
    x = torch.randn(8, args.width, device=device)
    loss = wrapped(x).float().square().mean()
    if not torch.isfinite(loss):
        raise ValueError('Non-finite CUDA loss')
    mark('forward_complete', loss=float(loss.detach()))
    loss.backward()
    mark('backward_complete')
    optimizer.step()
    delta = torch.tensor(sum(float((p.detach() - b).abs().sum())
                             for p, b in zip(params, before)), dtype=torch.float64)
    dist.all_reduce(delta, group=control)
    if not torch.isfinite(delta) or delta <= 0:
        raise ValueError('Synthetic parameter update failed')
    mark('complete', passed=True, fp32_master_delta_l1=float(delta))
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
