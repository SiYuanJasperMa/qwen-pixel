"""Two-GPU canary: a slow CPU writer exceeds the GPU collective timeout."""
import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import sys
import time

import torch
import torch.distributed as dist

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'train'))
from checkpoint_io_sync import create_checkpoint_io_group,wait_for_checkpoint_io


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--mode',choices=['nccl','gloo'],required=True)
    args=parser.parse_args()
    rank=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    device=torch.device('cuda',rank)
    # Communicator initialization can take seconds; shorten only the later
    # collective timeout, after both ranks have completed their warmup.
    dist.init_process_group('nccl',timeout=timedelta(seconds=120),device_id=device)
    group=create_checkpoint_io_group(30) if args.mode=='gloo' else None
    value=torch.ones(1,device=device)
    dist.all_reduce(value)
    torch.cuda.synchronize()
    dist.distributed_c10d._set_pg_timeout(timedelta(seconds=3))
    if rank==0:time.sleep(8)
    if group is not None:wait_for_checkpoint_io(group)
    else:dist.barrier()
    dist.all_reduce(value)
    torch.cuda.synchronize()
    assert value.item()==4
    print(json.dumps({'mode':args.mode,'rank':rank,'next_gpu_update_ready':True}),flush=True)
    dist.destroy_process_group()


if __name__=='__main__':main()
