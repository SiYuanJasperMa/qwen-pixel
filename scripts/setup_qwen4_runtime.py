"""Build an isolated official Qwen4 runtime without editing existing packages."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--environment', type=Path, required=True)
    p.add_argument('--base-python', required=True)
    p.add_argument('--base-packages', type=Path, required=True)
    p.add_argument('--runtime', type=Path, required=True)
    p.add_argument('--uv', required=True)
    p.add_argument('--mode', choices=['train', 'inference'], required=True)
    p.add_argument('--vllm-spec')
    args = p.parse_args()
    if not all(str(d.resolve()).startswith('/mnt/bn/') for d in
               [args.environment, args.runtime, args.base_packages]):
        raise ValueError('Environment and cache must use cloud storage')
    if args.environment.exists():
        raise ValueError('Fresh isolated environment required')
    args.runtime.mkdir(parents=True, exist_ok=True)
    state = {'stage': 'creating_environment', 'started_at': time.time(),
             'environment': str(args.environment), 'shared_packages_edited': False}

    def save():
        state['updated_at'] = time.time()
        (args.runtime / 'setup_state.json').write_text(json.dumps(state, indent=2) + '\n')

    save()
    env = os.environ.copy()
    for key, name in [('TMPDIR', 'tmp'), ('HF_HOME', 'hf'),
                      ('TORCH_EXTENSIONS_DIR', 'torch_extensions'),
                      ('TRITON_CACHE_DIR', 'triton')]:
        directory = args.runtime / name
        directory.mkdir(exist_ok=True)
        env[key] = str(directory)
    env.update(PYTHONDONTWRITEBYTECODE='1', DS_BUILD_OPS='0',
               HF_ENDPOINT='https://hf-mirror.com',
               UV_CACHE_DIR=str(args.runtime / 'uv_cache'),
               LD_LIBRARY_PATH='/mnt/bn/embodied-lf3/masiyuan/qwen_pixel/benchmarks/five_suite_20261128/runtime/cuda_compat13/usr/local/cuda-13.0/compat')
    try:
        subprocess.run([args.uv, 'venv', '--python', args.base_python, str(args.environment)],
                       env=env, check=True)
        py = str(args.environment / 'bin/python')
        packages = next((args.environment / 'lib').glob('python*/site-packages'))
        # New wheels take precedence. Existing wheels are a read-only fallback
        # to avoid copying the old CUDA environment merely to reuse dependencies.
        (packages / 'existing_runtime_readonly.pth').write_text(str(args.base_packages) + '\n')
        state['stage'] = 'installing_official_releases'
        save()
        # DeepSpeed's build needs its build tools and PyTorch already installed.
        subprocess.run([args.uv, 'pip', 'install', '--python', py, '--no-cache',
                        'setuptools==80.9.0', 'wheel==0.45.1', 'torch==2.14.0',
                        'torchvision==0.29.2'], env=env, check=True)
        # The frozen prompt and parser import the executor and teacher client. The
        # fallback path exposes mistral_common, whose jsonschema import needs attrs.
        # Qwen4 linear attention uses Triton kernels from flash-linear-attention,
        # whose backward launches need cloudpickle.
        requirements = ['transformers==5.26.0', 'tiktoken', 'accelerate>=1.10.0',
                        'torch==2.14.0', 'torchvision==0.29.2',
                        'pyarrow==25.0.1', 'openai==3.52.0', 'attrs==26.1.0',
                        'flash-linear-attention==0.5.2', 'cloudpickle==3.1.2']
        if args.mode == 'train':
            requirements.append('deepspeed==0.20.2')
        elif args.vllm_spec:
            requirements.append(args.vllm_spec)
        else:
            raise ValueError('Inference requires an explicitly pinned Qwen4-compatible vLLM build')
        subprocess.run([args.uv, 'pip', 'install', '--python', py, '--upgrade', '--no-cache',
                        '--no-build-isolation', *requirements],
                       env=env, check=True)
        state['stage'] = 'verifying_architecture'
        save()
        probe = ('import json,transformers,torch; '
                 'from transformers import Qwen4MoeForConditionalGeneration; '
                 'result={"transformers":transformers.__version__, '
                 '"torch":str(torch.__version__),"architecture":"qwen4_moe"}; ')
        if args.mode == 'train':
            probe += 'import deepspeed; result["deepspeed"]=deepspeed.__version__; '
        else:
            probe += ('import vllm; from vllm.model_executor.models import ModelRegistry; '
                      'assert "Qwen4MoeForConditionalGeneration" in ModelRegistry.get_supported_archs(); '
                      'result["vllm"]=vllm.__version__; ')
        probe += 'print(json.dumps(result))'
        result = subprocess.run([py, '-c', probe], env=env, check=True,
                                stdout=subprocess.PIPE, text=True)
        # Some imports also emit informational lines; the probe JSON is last.
        identity = json.loads(result.stdout.strip().splitlines()[-1])
        state.update(stage='complete', versions=identity, completed_at=time.time())
        save()
        print(json.dumps(state), flush=True)
    except Exception as exc:
        state.update(stage='failed', error_type=type(exc).__name__,
                     error=str(exc)[:1000], ended_at=time.time())
        save()
        raise


if __name__ == '__main__':
    main()
