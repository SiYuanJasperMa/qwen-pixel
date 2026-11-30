"""Isolate image dependencies and keep every writable cache on the cloud disk."""
import os
from pathlib import Path
import sys

def configure():
    root = Path(os.environ.get('QWEN_PIXEL_RUNTIME_ROOT', str(Path(__file__).resolve().parent)))
    site = root / 'runtime/site'
    sys.dont_write_bytecode = True
    sys.path[:] = [str(site)] + [p for p in sys.path if 'site-packages' not in p and p != str(site)]
    for variable, folder in {
        'TMPDIR': 'tmp', 'HF_HOME': 'hf_cache', 'XDG_CACHE_HOME': 'cache',
        'TORCH_HOME': 'torch_cache', 'TORCHINDUCTOR_CACHE_DIR': 'inductor_cache',
        'TRITON_CACHE_DIR': 'triton_cache', 'MPLCONFIGDIR': 'mpl_cache',
        'QWEN_PIXEL_EXEC_SLOT_DIR': 'execution_slots',
        'QWEN_PIXEL_GENERATION_SLOT_DIR': 'generation_slots',
    }.items():
        path = root / 'runtime' / folder
        path.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(path)
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
