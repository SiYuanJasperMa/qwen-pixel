"""Run the existing trainer in the verified image-only cloud runtime."""
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
runtime = Path(os.environ['QWEN_PIXEL_RUNTIME_ROOT'])
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'benchmarks/five_suite_20261128'))
from runtime_bootstrap import configure
configure()
from run_pixel_sft import main
import json
import torch
import importlib.util

print(json.dumps({'IMAGE_ONLY_TRAINING_RUNTIME_READY': {
    'torch_version': str(torch.__version__), 'torch_cuda': torch.version.cuda,
    'audio_package_available': importlib.util.find_spec('torchaudio') is not None,
    'runtime_root': str(runtime)}}), flush=True)

if __name__ == '__main__':
    main()
