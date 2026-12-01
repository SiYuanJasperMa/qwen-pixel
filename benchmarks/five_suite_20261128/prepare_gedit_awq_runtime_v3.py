"""Build an isolated image-only AWQ evaluator environment on the cloud volume."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.dont_write_bytecode = True

REQUIREMENTS = [
    'torch==2.6.0', 'torchvision==0.21.0', 'transformers==4.51.3',
    'autoawq==0.2.8', 'autoawq-kernels==0.0.9', 'qwen-vl-utils==0.0.8',
    'accelerate==1.6.0', 'numpy==1.26.4', 'pillow==11.1.0',
    'einops==0.8.1', 'safetensors==0.5.3', 'sentencepiece==0.2.0',
]


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--project', type=Path, required=True)
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    project = args.project.resolve()
    if not project.is_relative_to(Path('/mnt/bn/embodied-lf3/masiyuan/qwen_pixel')):
        raise ValueError('Evaluator environment must stay in the authorized cloud workspace')
    base = project / 'benchmarks/five_suite_20261128'
    root = base / 'runtime/gedit_awq_v3'
    envdir = root / 'env'
    root.mkdir(parents=True, exist_ok=True)
    identity = {'requirements': REQUIREMENTS, 'python_major_minor': list(sys.version_info[:2]),
                'source_script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'official_environment': 'torch2.6/autoawq0.2.8/kernels0.0.9/qwen-vl-utils0.0.8',
                'version_difference': 'Official YAML specifies transformers4.52.0.dev0 without a git revision; use released4.51.3 with Qwen2.5-VL/AWQ support and disclose the difference.',
                'isolation': 'No system-site-packages; active training environment not modified',
                'model_loaded': False}
    identity_path = root / 'identity.json'
    if identity_path.exists():
        if json.loads(identity_path.read_text()) != identity:
            raise ValueError('Existing evaluator environment belongs to different code or dependencies')
        if not args.resume:
            raise ValueError('Previous environment state exists; inspect before explicitly resuming')
    else:
        if envdir.exists():
            raise ValueError('Unidentified environment directory exists; preserve it')
        write(identity_path, identity)
    temporary = root / 'tmp'
    temporary.mkdir(exist_ok=True)
    child_env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', TMPDIR=str(temporary),
                     PIP_CACHE_DIR=str(root / 'pip_cache'), HF_HOME=str(root / 'hf'),
                     HF_HUB_DISABLE_XET='1', PIP_DISABLE_PIP_VERSION_CHECK='1',
                     TORCH_HOME=str(root / 'torch'), TORCH_EXTENSIONS_DIR=str(root / 'torch_extensions'),
                     TRITON_CACHE_DIR=str(root / 'triton'), XDG_CACHE_HOME=str(root / 'cache'),
                     CUDA_CACHE_PATH=str(root / 'cuda_cache'))
    for name in ['PYTHONPATH', 'PYTHONHOME', 'PIP_TARGET', 'PIP_PREFIX']:
        child_env.pop(name, None)
    child_env['PYTHONNOUSERSITE'] = '1'
    child_env['PIP_USER'] = 'false'
    child_env['http_proxy'] = 'http://sys-proxy-rd-relay.byted.org:8118'
    child_env['https_proxy'] = 'http://sys-proxy-rd-relay.byted.org:8118'
    status = {'status': 'creating_environment', 'started': time.time(), 'model_loaded': False}
    write(root / 'status.json', status)
    commands = []
    def run_checked(command):
        try:
            subprocess.run(command, env=child_env, check=True)
        except Exception as exc:
            status.update(status='failed', finished=time.time(), error_type=type(exc).__name__, error=str(exc)[:1000])
            write(root / 'status.json', status)
            raise
    if not (envdir / 'bin/python').exists():
        command = [sys.executable, '-m', 'venv', '--without-pip', str(envdir)]
        print(json.dumps({'environment_command': command}), flush=True)
        run_checked(command)
        commands.append(command)
    req = root / 'requirements.txt'
    req.write_text('\n'.join(REQUIREMENTS) + '\n')
    python = str(envdir / 'bin/python')
    # The Debian base has no ensurepip. pip --python installs only into this
    # fresh environment; the active training environment stays unchanged.
    bootstrap = [sys.executable, '-m', 'pip', '--python', python, 'install',
                 '--no-cache-dir', '--index-url', 'https://pypi.org/simple',
                 '--timeout', '30', '--retries', '2', 'pip==25.1.1']
    print(json.dumps({'environment_command': bootstrap}), flush=True)
    run_checked(bootstrap)
    command = [python, '-m', 'pip', 'install', '--no-cache-dir', '--index-url',
               'https://pypi.org/simple', '--timeout', '30', '--retries', '2', '-r', str(req)]
    status.update(status='installing_pinned_dependencies', command=command)
    write(root / 'status.json', status)
    print(json.dumps({'environment_command': command, 'requirements': REQUIREMENTS}), flush=True)
    try:
        base_requirements = root / 'base_requirements.txt'
        base_requirements.write_text('\n'.join([r for r in REQUIREMENTS if not r.startswith('autoawq')]
                                               + ['setuptools==75.8.0', 'wheel==0.45.1']) + '\n')
        base_command = [*command[:-1], str(base_requirements)]
        print(json.dumps({'environment_command': base_command}), flush=True)
        subprocess.run(base_command, env=child_env, check=True)
        # AutoAWQ's source metadata imports torch. Build it only after torch is
        # installed, and use that isolated environment for build requirements.
        awq_command = [python, '-m', 'pip', 'install', '--no-cache-dir', '--no-build-isolation',
                       '--index-url', 'https://pypi.org/simple', '--timeout', '30', '--retries', '2',
                       'autoawq==0.2.8', 'autoawq-kernels==0.0.9']
        print(json.dumps({'environment_command': awq_command}), flush=True)
        subprocess.run(awq_command, env=child_env, check=True)
        commands.append(command)
        freeze = subprocess.check_output([python, '-m', 'pip', 'freeze'], env=child_env, text=True)
        (root / 'installed_versions.txt').write_text(freeze)
        probe = [python, '-c',
                 'import json,torch,transformers,importlib.metadata as m; '
                 'from transformers import Qwen2_5_VLForConditionalGeneration; '
                 'import awq; import awq_ext; '
                 'print(json.dumps({"torch":torch.__version__,"cuda":torch.version.cuda,'
                 '"transformers":transformers.__version__,"autoawq":m.version("autoawq"),'
                 '"kernels":m.version("autoawq-kernels"),"qwen_vl_utils":m.version("qwen-vl-utils")}))']
        result = subprocess.run(probe, env=child_env, capture_output=True, text=True)
        (root / 'import_probe_stdout.txt').write_text(result.stdout)
        (root / 'import_probe_stderr.txt').write_text(result.stderr)
        if result.returncode:
            raise RuntimeError('Pinned AWQ import probe failed; inspect the saved stderr')
        versions = json.loads(result.stdout.strip().splitlines()[-1])
        if not versions['torch'].startswith('2.6.0') or versions['transformers'] != '4.51.3':
            raise ValueError('Evaluator runtime versions differ from the pinned requirements')
        if versions['autoawq'] != '0.2.8' or versions['kernels'] != '0.0.9' or versions['qwen_vl_utils'] != '0.0.8':
            raise ValueError('AWQ kernel or vision preprocessing dependency differs from the pinned requirements')
        status.update(status='runtime_verified_not_model_loaded', finished=time.time(), versions=versions,
                      installed_versions_sha256=hashlib.sha256(freeze.encode()).hexdigest())
        write(root / 'status.json', status)
        write(root / 'passed.json', {**identity, **status})
        print(json.dumps(status), flush=True)
    except Exception as exc:
        status.update(status='failed', finished=time.time(), error_type=type(exc).__name__, error=str(exc)[:1000])
        write(root / 'status.json', status)
        raise


if __name__ == '__main__':
    main()
