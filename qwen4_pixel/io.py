import hashlib
import json
import os
from pathlib import Path
import sys


MODEL_ID = 'Qwen/Qwen4-35B-A3B'


def configure(runtime):
    runtime = Path(runtime)
    if not str(runtime.resolve()).startswith('/mnt/bn/'):
        raise ValueError('Runtime must use cloud storage')
    for key, name in [('TMPDIR', 'tmp'), ('HF_HOME', 'hf'),
                      ('XDG_CACHE_HOME', 'cache'), ('TORCH_HOME', 'torch'),
                      ('TORCH_EXTENSIONS_DIR', 'torch_extensions'),
                      ('TRITON_CACHE_DIR', 'triton'), ('VLLM_CACHE_ROOT', 'vllm'),
                      ('TORCHINDUCTOR_CACHE_DIR', 'inductor'),
                      ('VLLM_RPC_BASE_PATH', 'rpc')]:
        # Communication rendezvous belongs in shared RAM, not on an NFS mount.
        if key == 'TMPDIR' and os.environ.get('QWEN_PIXEL_IPC_TMPDIR'):
            directory = Path(os.environ['QWEN_PIXEL_IPC_TMPDIR'])
            if not str(directory.resolve()).startswith('/dev/shm/'):
                raise ValueError('IPC temporary files must use shared RAM')
            directory.mkdir(parents=True, exist_ok=True)
            os.environ[key] = str(directory)
            continue
        # Keep an explicit short IPC alias: Linux sockets allow only 107 bytes.
        if key == 'VLLM_RPC_BASE_PATH' and os.environ.get(key):
            continue
        directory = runtime / name
        directory.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(directory)
    os.environ.update(HF_ENDPOINT='https://hf-mirror.com',
                      PYTHONDONTWRITEBYTECODE='1')
    sys.dont_write_bytecode = True


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 ** 2), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def authorization(project, kind):
    policy = json.loads((Path(project) / 'TRAINING_POLICY.json').read_text())
    experiment = policy.get('qwen4_experiment', {})
    if experiment.get('model_id') != MODEL_ID or not experiment.get(kind + '_authorized'):
        raise ValueError('Current policy does not authorize this Qwen4 experiment')


def conversation(row):
    # The supervised answer is added separately; no target, mask or metadata
    # field is ever incorporated into the student observation.
    return [{'role': 'system', 'content': row['system']},
            {'role': 'user', 'content': [
                {'type': 'image', 'image': row['image']},
                {'type': 'text', 'text': row['instruction']}]}]


def encode(processor, row, supervised=False, max_length=8192):
    import torch
    messages = conversation(row)
    options = dict(tools=[], tokenize=True, return_dict=True,
                   return_tensors='pt', reasoning_effort='off',
                   preserve_thinking=True)
    prefix = processor.apply_chat_template(messages, add_generation_prompt=True,
                                           **options)
    if not supervised:
        return prefix
    complete = processor.apply_chat_template(
        messages + [{'role': 'assistant', 'content': row['answer']}],
        add_generation_prompt=False, **options)
    size = prefix['input_ids'].shape[1]
    if not torch.equal(prefix['input_ids'], complete['input_ids'][:, :size]):
        raise ValueError('Native supervised stream does not preserve inference prefix: ' + row['id'])
    if complete['input_ids'].shape[1] > max_length:
        raise ValueError('Frozen row exceeds native Qwen4 token budget: ' + row['id'])
    labels = complete['input_ids'].clone()
    labels[:, :size] = -100
    if not labels.ne(-100).any():
        raise ValueError('No supervised assistant tokens')
    complete['labels'] = labels
    return complete
