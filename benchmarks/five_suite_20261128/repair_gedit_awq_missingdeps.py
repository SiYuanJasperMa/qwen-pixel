"""Restore declared model/data versions inside the existing isolated AWQ environment."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

PINS = ['pytz==2025.2', 'six==1.17.0']


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--project', type=Path, required=True)
    args = p.parse_args()
    base = args.project / 'benchmarks/five_suite_20261128'
    previous = json.loads((base / 'runs/gedit_awq_runtime_h20_v3.json').read_text())
    if previous['status'] != 'failed' or previous['exit_code'] != 1:
        raise ValueError('Do not repair an active or unverified environment install')
    previous_repair = json.loads((base / 'runs/gedit_awq_versions_repair_h20_v1.json').read_text())
    if previous_repair['status'] != 'failed' or previous_repair['exit_code'] != 1:
        raise ValueError('Inspect the previous dependency repair before another action')
    root = base / 'runtime/gedit_awq_v3'
    python = str(root / 'env/bin/python')
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1',
               TMPDIR=str(root / 'tmp'), PIP_CACHE_DIR=str(root / 'pip_cache'),
               HF_HOME=str(root / 'hf'), TORCH_EXTENSIONS_DIR=str(root / 'torch_extensions'),
               XDG_CACHE_HOME=str(root / 'cache'), CUDA_CACHE_PATH=str(root / 'cuda_cache'),
               http_proxy='http://sys-proxy-rd-relay.byted.org:8118',
               https_proxy='http://sys-proxy-rd-relay.byted.org:8118')
    for key in ['PYTHONPATH', 'PYTHONHOME', 'PIP_TARGET', 'PIP_PREFIX']:
        env.pop(key, None)
    command = [python, '-m', 'pip', 'install', '--no-cache-dir', '--no-deps',
               '--index-url', 'https://pypi.org/simple', '--timeout', '30', '--retries', '2', *PINS]
    print(json.dumps({'targeted_dependency_repair': command}), flush=True)
    subprocess.run(command, env=env, check=True)
    probe = [python, '-c', 'import json,torch,transformers,awq,awq_ext,importlib.metadata as m; '
             'from transformers import Qwen2_5_VLForConditionalGeneration; '
             'print(json.dumps({"torch":torch.__version__,"cuda":torch.version.cuda,'
             '"transformers":transformers.__version__,"autoawq":m.version("autoawq"),'
             '"kernels":m.version("autoawq-kernels"),"qwen_vl_utils":m.version("qwen-vl-utils")}))']
    result = subprocess.run(probe, env=env, capture_output=True, text=True)
    (root / 'repaired_probe_stdout.txt').write_text(result.stdout)
    (root / 'repaired_probe_stderr.txt').write_text(result.stderr)
    if result.returncode:
        raise RuntimeError('Repaired AWQ import failed; inspect saved stderr before another change')
    versions = json.loads(result.stdout.strip().splitlines()[-1])
    if (not versions['torch'].startswith('2.6.0') or versions['transformers'] != '4.51.3'
            or versions['autoawq'] != '0.2.8' or versions['kernels'] != '0.0.9'
            or versions['qwen_vl_utils'] != '0.0.8'):
        raise ValueError('Actual evaluator dependencies differ from declared pins')
    frozen = subprocess.check_output([python, '-m', 'pip', 'freeze'], env=env, text=True)
    (root / 'repaired_installed_versions.txt').write_text(frozen)
    value = {'status': 'runtime_verified_not_model_loaded', 'versions': versions, 'model_loaded': False,
             'finished': time.time(), 'repair_script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             'installed_versions_sha256': hashlib.sha256(frozen.encode()).hexdigest(), 'targeted_pins': PINS,
             'dependency_metadata_override': 'AutoAWQ<=4.47.1 transformer metadata conflicts with Qwen2.5-VL; author YAML also uses newer4.52dev. Keep AWQ/kernel and use declared released4.51.3.',
             'version_difference': 'Declared released4.51.3 versus author4.52dev without fixed commit; author numpy/pandas/pyarrow/datasets versions retained'}
    (root / 'passed.json').write_text(json.dumps(value, indent=2) + '\n')
    (root / 'status.json').write_text(json.dumps(value, indent=2) + '\n')
    print(json.dumps(value), flush=True)


if __name__ == '__main__':
    main()
