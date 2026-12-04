"""CPU/meta structural audit; no checkpoint tensor payload or model forward."""
import argparse
import collections
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import sys
import time

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from qwen4_pixel.io import configure, sha, write


def read_headers(model, complete):
    tensors, groups = {}, collections.defaultdict(list)
    for filename in complete['weight_files_sha256']:
        with (model / filename).open('rb') as stream:
            size = struct.unpack('<Q', stream.read(8))[0]
            if size > 64 * 1024 ** 2:
                raise ValueError('Unexpected checkpoint header size')
            header = json.loads(stream.read(size))
        for name, value in header.items():
            if name == '__metadata__':
                continue
            if name in tensors:
                raise ValueError('Duplicate checkpoint tensor')
            item = {'shape': value['shape'], 'dtype': value['dtype'],
                    'elements': math.prod(value['shape']),
                    'bytes': value['data_offsets'][1] - value['data_offsets'][0]}
            tensors[name] = item
            match = re.fullmatch(r'(.+\.ngram_embedding)\.shard_(\d+)\.weight', name)
            if match:
                groups[match[1]].append((int(match[2]), name, item))
    logical = dict(tensors)
    for prefix, parts in groups.items():
        parts.sort()
        if [index for index, _, _ in parts] != list(range(128)):
            raise ValueError('Pinned n-gram table must contain 128 contiguous pieces')
        if len({(tuple(item['shape'][1:]), item['dtype']) for _, _, item in parts}) != 1:
            raise ValueError('Inconsistent n-gram piece shape or dtype')
        for _, name, _ in parts:
            del logical[name]
        logical[prefix + '.weight'] = {
            'shape': [sum(item['shape'][0] for _, _, item in parts), *parts[0][2]['shape'][1:]],
            'dtype': parts[0][2]['dtype'], 'elements': sum(item['elements'] for _, _, item in parts),
            'bytes': sum(item['bytes'] for _, _, item in parts), 'serialized_parts': len(parts)}
    return tensors, logical


def meta_scope(model):
    import torch
    import transformers
    from transformers import AutoConfig, Qwen4MoeForConditionalGeneration
    config = AutoConfig.from_pretrained(model, local_files_only=True, trust_remote_code=False)
    config._attn_implementation = 'sdpa'
    with torch.device('meta'):
        native = Qwen4MoeForConditionalGeneration(config)
    params = dict(native.named_parameters())
    if not all(value.is_meta for value in params.values()) or torch.cuda.is_initialized():
        raise ValueError('This structural audit must not allocate model weights or initialize CUDA')
    result = {'model_class': type(native).__name__, 'transformers': transformers.__version__,
              'torch': str(torch.__version__), 'all_parameters_meta': True,
              'parameters': {name: {'shape': list(value.shape), 'elements': value.numel(),
                                   'requires_grad': value.requires_grad} for name, value in params.items()}}
    del native
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--runtime', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Fresh audit output required')
    if not str(args.output.resolve()).startswith('/mnt/bn/'):
        raise ValueError('Audit outputs must remain on cloud storage')
    os.environ.update(CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    configure(args.runtime)
    base = args.plan.resolve().parent
    plan = json.loads(args.plan.read_text())
    model = base / plan['model_directory']
    complete = json.loads((model / 'model_snapshot_complete.json').read_text())
    if (complete['model_id'] != plan['model_id'] or complete['revision'] != plan['model_revision']
            or complete['weight_shards'] != 33 or len(complete['weight_files_sha256']) != 33):
        raise ValueError('Pinned complete checkpoint receipt differs')
    tensors, logical = read_headers(model, complete)
    ngrams = {name: item for name, item in logical.items() if name.endswith('.ngram_embedding.weight')}
    if len(ngrams) != 1:
        raise ValueError('Expected one native n-gram table')
    ngram_name, ngram = next(iter(ngrams.items()))
    args.output.mkdir(parents=True)
    write(args.output / 'checkpoint_headers.json', tensors)
    scope, error = None, None
    try:
        scope = meta_scope(str(model))
        write(args.output / 'native_meta_scope.json', scope)
    except Exception as exc:
        error = {'type': type(exc).__name__, 'message': str(exc)}
    params = scope['parameters'] if scope else None
    missing = [name for name in params if name not in logical] if params else None
    mismatches = [name for name in params if name in logical and params[name]['shape'] != logical[name]['shape']] if params else None
    verified = scope is not None and not missing and not mismatches
    total = sum(item['elements'] for item in params.values()) if verified else None
    world = plan['gpu_count']
    gib = 1024 ** 3
    # Conservative ZeRO-3 floor: gathered BF16 table, dense BF16 table gradient,
    # and resident shards of the other parameters. Excludes table's own shard,
    # other gradients, activations, communication workspaces and CUDA caches.
    naive_floor = ngram['elements'] * 4 + (total - ngram['elements']) * 2 / world if total else None
    state_floor = total * 4 / world if total else None
    cpu_states = total * 12 if total else None
    trainer = (CODE / 'qwen4_pixel/train.py').read_text()
    freezes = 'ngram_embedding.weight' in trainer and 'model.get_parameter(name).requires_grad_(False)' in trainer
    summary = {'at': time.time(), 'model_id': plan['model_id'], 'model_revision': plan['model_revision'],
               'code_commit': CODE.name, 'audit_script_sha256': sha(__file__),
               'checkpoint_tensors': len(tensors), 'checkpoint_tensor_elements': sum(v['elements'] for v in tensors.values()),
               'checkpoint_tensor_bytes': sum(v['bytes'] for v in tensors.values()),
               'checkpoint_tensor_payload_loaded': False, 'model_forward_calls': 0,
               'gpu_model_execution': False, 'sft_launched': False,
               'cpu_meta_scope_verified': verified, 'meta_error': error,
               'missing_parameter_keys': missing, 'shape_mismatches': mismatches,
               'native_parameter_elements': total,
               'native_vision_parameter_elements': sum(v['elements'] for n, v in params.items() if 'visual' in n or 'vision' in n) if verified else None,
               'native_ngram_parameter': {'name': ngram_name, **ngram},
               'checked_trainer_freezes_ngram': freezes,
               'checked_trainer_sha256': sha(CODE / 'qwen4_pixel/train.py'),
               'world_size_assumption': world, 'nominal_gpu_gib_assumption': 80,
               'naive_zero3_minimum_peak_gib': naive_floor / gib if naive_floor else None,
               'naive_zero3_floor_exceeds_nominal_gpu': naive_floor > 80 * gib if naive_floor else None,
               'row_sharded_weight_and_gradient_floor_gib_per_gpu': state_floor / gib if state_floor else None,
               'fp32_master_and_adam_moments_gib_cpu_total': cpu_states / gib if cpu_states else None,
               'memory_values_are_static_estimates': True,
               'row_sharded_training_implemented_or_verified': False,
               'full_parameter_gpu_update_verified': None}
    write(args.output / 'summary.json', summary)
    render = lambda value: '未知' if value is None else f'{value:.2f}'
    report = '\n'.join([
        '# Qwen4 全参数训练准备：CPU 核查', '',
        f"固定模型：{plan['model_id']}，revision `{plan['model_revision']}`。", '',
        '本轮仅读取 checkpoint 头部并构建 meta 模型。没有加载权重数据、执行模型 forward、生成 benchmark 答复或启动 SFT。', '',
        f"原生参数与 checkpoint 逻辑形状核对：{'通过' if verified else '未确认'}。",
        f"原生参数元素数：{total if total is not None else '未知'}。", '',
        f"n-gram 表为 `{ngram_name}`，形状 {ngram['shape']}，{ngram['elements']} 个元素，BF16 权重 {ngram['bytes']/gib:.2f} GiB。",
        'checkpoint 中的 128 个保存分块在原生模型中合并成一个参数；保存分块不等于运行时按卡分片。', '',
        '| 静态内存估算 | 结果 |', '|---|---:|',
        f"| 普通 ZeRO-3 大表聚合时的保守峰值下界 | {render(summary['naive_zero3_minimum_peak_gib'])} GiB / GPU |",
        f"| 假设全部参数含大表按 8 卡分片，BF16 权重与梯度下界 | {render(summary['row_sharded_weight_and_gradient_floor_gib_per_gpu'])} GiB / GPU |",
        f"| 全参数 FP32 master 与 Adam 两项状态 | {render(summary['fp32_master_and_adam_moments_gib_cpu_total'])} GiB CPU 总量 |", '',
        '以上是静态下界；未计入激活、通信工作区、CUDA 缓存、CPU staging 和导出 checkpoint 时的内存。不是训练可启动证明。', '',
        f"当前检查的 trainer 是否冻结 n-gram 表：{'是' if freezes else '未检测到该固定写法'}。",
        '恢复全参数训练前，需要实现并验证大表的运行时分片或独立 CPU 训练路径；单纯继续使用冻结大表的旧冒烟实现不能算全参数 SFT。',
        '验收仍要求真实 GPU forward、视觉/语言及大表参数更新、2515 次更新、完整一轮 checkpoint 和冻结 EditVal-200 后测。', '',
        '本轮没有验证任何 GPU 参数更新；SFT 和 RL 继续遵循当前暂停策略。', ''])
    (args.output / 'REPORT.md').write_text(report)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0 if verified else 2


if __name__ == '__main__':
    raise SystemExit(main())
