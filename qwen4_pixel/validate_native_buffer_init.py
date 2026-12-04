"""Check native meta rotary materialization on CPU, without model weights."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--runtime', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or not args.output.resolve().is_relative_to(Path('/mnt/bn')):
        raise ValueError('Use a fresh cloud output')
    if len(CODE.name) != 40 or any(c not in '0123456789abcdef' for c in CODE.name):
        raise ValueError('Use an immutable fixed code release')
    os.environ.update(CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1',
                      HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    from qwen4_pixel.io import configure
    configure(args.runtime)
    import torch
    import transformers
    from transformers import AutoConfig, Qwen4MoeForConditionalGeneration
    from qwen4_pixel.native_buffer_init import initialize_meta_rotary_buffers
    torch.set_num_threads(1)
    if transformers.__version__ != '5.26.0':
        raise ValueError('Bind the selected native Transformers 5.26.0')
    started = time.time()
    root = args.plan.resolve().parent
    plan = json.loads(args.plan.read_text())
    model_path = root / plan['model_directory']
    complete = json.loads((model_path / 'model_snapshot_complete.json').read_text())
    assert complete['model_id'] == plan['model_id'] and complete['revision'] == plan['model_revision']
    assert complete['weight_shards'] == len(complete['weight_files_sha256']) == 33
    config = AutoConfig.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    config._attn_implementation = 'sdpa'
    with torch.device('meta'):
        model = Qwen4MoeForConditionalGeneration(config)
    parameters = {name: id(value) for name, value in model.named_parameters()}
    state = {name: (list(value.shape), str(value.dtype), value.device.type)
             for name, value in model.state_dict().items()}
    persistent = {path + '.' + name: id(module._buffers[name])
                  for path, module in model.named_modules()
                  for name in module._buffers if name not in module._non_persistent_buffers_set}
    generated = [(path, module) for path, module in model.named_modules()
                 if module._non_persistent_buffers_set]
    assert len(generated) == 2
    rejected = []
    model.register_buffer('unknown_generated_buffer', torch.empty(1, device='meta'), persistent=False)
    try:
        initialize_meta_rotary_buffers(model)
    except ValueError:
        rejected.append('unknown_nonpersistent_buffer')
    else:
        raise AssertionError('Unknown buffer was silently materialized')
    del model.unknown_generated_buffer
    target = generated[0][1]
    original = target.inv_freq
    target.inv_freq = torch.empty(1, device='meta')
    try:
        initialize_meta_rotary_buffers(model)
    except ValueError:
        rejected.append('wrong_native_rotary_shape')
    else:
        raise AssertionError('Wrong buffer shape was silently accepted')
    target.inv_freq = original
    assert all(value.is_meta for _, m in generated for name, value in m.named_buffers())
    result = initialize_meta_rotary_buffers(model)
    assert len(result['initialized_buffers']) == 4
    checks = []
    for path, module in generated:
        with torch.device('cpu'):
            reference = type(module)(module.config)
        for name in sorted(module._non_persistent_buffers_set):
            value = module._buffers[name]
            assert torch.equal(value, reference._buffers[name])
            assert float(value[0]) == 1. and bool((value[1:] <= value[:-1]).all())
            assert path + '.' + name not in model.state_dict()
            checks.append({'name': path + '.' + name, 'shape': list(value.shape),
                           'dtype': str(value.dtype), 'constructor_max_error': 0.,
                           'finite_and_monotonic': True, 'excluded_from_saved_state': True})
    before_again = {name: value.detach().clone() for name, value in model.named_buffers()
                    if not value.is_meta}
    try:
        initialize_meta_rotary_buffers(model)
    except ValueError:
        rejected.append('already_materialized_buffer')
    else:
        raise AssertionError('Existing numerical buffers were replaced')
    assert all(torch.equal(before, model.get_buffer(name)) for name, before in before_again.items())
    assert parameters == {name: id(value) for name, value in model.named_parameters()}
    assert all(value.is_meta for value in model.parameters())
    assert state == {name: (list(value.shape), str(value.dtype), value.device.type)
                     for name, value in model.state_dict().items()}
    assert all(model.get_buffer(name).is_meta and id(model.get_buffer(name)) == identity
               for name, identity in persistent.items())
    assert not torch.cuda.is_initialized()
    summary = {'passed': True, 'scope': 'Native meta model and four generated CPU rotary buffers only',
               'code_commit': CODE.name, 'model_id': plan['model_id'], 'model_revision': plan['model_revision'],
               'transformers': transformers.__version__, 'generated_buffers': checks,
               'rejected_inputs': rejected, 'saved_state_unchanged': True,
               'parameter_objects_preserved': True, 'all_parameters_remain_meta': True,
               'persistent_buffers_preserved_and_still_meta': True,
               'generated_buffer_dtype': 'float32', 'pretrained_weights_loaded': False,
               'native_qwen4_forward_calls': 0, 'benchmark_calls': 0, 'sft_launched': False,
               'gpu_parameter_update_verified': None, 'full_model_checkpoint_verified': False,
               'full_qwen4_trainer_integrated': False,
               'initializer_sha256': hashlib.sha256((CODE / 'qwen4_pixel/native_buffer_init.py').read_bytes()).hexdigest(),
               'validator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'elapsed_seconds': time.time() - started}
    args.output.mkdir(parents=True)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    (args.output / 'REPORT.md').write_text(
        '# Qwen4 原生旋转位置编码临时 buffer 的 CPU 初始化\n\n'
        f'固定代码：`{CODE.name}`。原生 Transformers 5.26 meta 模型包含 2 个旋转位置编码模块、'
        '4 个不进入 checkpoint 的 buffer。使用原生无参数模块构造函数在 CPU 生成 FP32 数值，'
        '与直接构造的原生参考逐元素一致，并检查有限性和单调性。\n\n'
        '未知临时 buffer、错误形状及重复初始化均在修改 buffer 前被拒绝。所有模型参数仍为 meta；'
        '持久 n-gram 状态对象及完整保存规格没有变化。FSDP 接入应保持这些临时 buffer 的 FP32 精度。\n\n'
        '本次没有加载预训练权重、执行模型 forward、运行 CUDA、调用 benchmark、启动 SFT 或导出完整 checkpoint。'
        '完整模型加载、FSDP 与行分片接入、首更新和整轮训练仍待完成。\n')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
