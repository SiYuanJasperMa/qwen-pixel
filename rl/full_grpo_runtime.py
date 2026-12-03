"""Cloud-only caches without replacing the selected Python environment."""
import os
from pathlib import Path
import sys


def configure(runtime,short_ipc=False):
    runtime=Path(runtime).resolve()
    if not runtime.is_relative_to(Path('/mnt/bn')):
        raise ValueError('RL runtime and caches must stay on the cloud disk')
    sys.dont_write_bytecode=True
    for key,name in {'TMPDIR':'tmp','HF_HOME':'hf','XDG_CACHE_HOME':'cache',
        'TORCH_HOME':'torch','TRITON_CACHE_DIR':'triton','TORCHINDUCTOR_CACHE_DIR':'inductor',
        'VLLM_CACHE_ROOT':'vllm','CUDA_CACHE_PATH':'cuda','VLLM_RPC_BASE_PATH':'ipc',
        'TORCH_EXTENSIONS_DIR':'extensions','PYTORCH_KERNEL_CACHE_PATH':'cuda_kernels',
        'QWEN_PIXEL_EXEC_SLOT_DIR':'execution_slots'}.items():
        path=runtime/name;path.mkdir(parents=True,exist_ok=True);os.environ[key]=str(path)
    os.environ['PYTHONDONTWRITEBYTECODE']='1'
    if short_ipc:
        # Unix sockets have a short path limit. Keep the real directory on the
        # cloud disk and use relative socket names inherited by vLLM children.
        os.chdir(runtime/'ipc')
        os.environ['VLLM_RPC_BASE_PATH']='.'
