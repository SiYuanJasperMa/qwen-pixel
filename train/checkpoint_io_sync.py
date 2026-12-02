"""Wait for CPU checkpoint I/O without queuing an NCCL GPU collective."""
from datetime import timedelta

import torch.distributed as dist


def create_checkpoint_io_group(timeout_seconds=7200):
    if timeout_seconds <= 0:
        raise ValueError('Checkpoint I/O timeout must be positive')
    return dist.new_group(backend='gloo', timeout=timedelta(seconds=timeout_seconds))


def wait_for_checkpoint_io(group):
    if dist.get_backend(group) != 'gloo':
        raise ValueError('Checkpoint disk writes must use the CPU Gloo group')
    dist.barrier(group=group)
