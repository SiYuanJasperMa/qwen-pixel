"""Bound native CPU work across independent teacher processes on this host."""
import contextlib
import fcntl
import os
import time
from pathlib import Path

EXECUTION_ENVIRONMENT='native_threads1_slots8_20261126'


@contextlib.contextmanager
def execution_slot(folder=None,capacity=None):
    folder=Path(folder or os.environ.get('QWEN_PIXEL_EXEC_SLOT_DIR', '/tmp/qwen_pixel_execution_slots'));folder.mkdir(parents=True,exist_ok=True)
    capacity=int(capacity or os.environ.get('QWEN_PIXEL_EXEC_SLOTS','8'))
    if capacity<1:raise ValueError('Execution capacity must be positive')
    started=time.monotonic();handle=None
    while handle is None:
        for i in range(capacity):
            h=(folder/f'{i}.lock').open('a')
            try:fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:h.close();continue
            handle=h;break
        if handle is None:time.sleep(.2)
    try:yield time.monotonic()-started
    finally:
        fcntl.flock(handle,fcntl.LOCK_UN);handle.close()


def native_environment():
    return {**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1',
            'MKL_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1'}


@contextlib.contextmanager
def generation_slot(teacher):
    # Queued logical jobs hold paths, not multiple copies of large base64 images.
    # The 32GiB controller must not encode hundreds of image pairs simultaneously.
    root=Path(os.environ.get('QWEN_PIXEL_GENERATION_SLOT_DIR', '/tmp/qwen_pixel_generation_slots'))
    per_model=64 if teacher in ('gpt61','gpt62') else 16
    with execution_slot(root/teacher,per_model):
        with execution_slot(root/'total',96):yield
