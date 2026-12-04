"""CPU native export schema and tiny checkpoint candidate integrity checks."""
import argparse
import copy
import json
import math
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
    parser.add_argument('--code-commit', required=True)
    args = parser.parse_args()
    if args.output.exists() or not str(args.output.resolve()).startswith('/mnt/bn/'):
        raise ValueError('Use a fresh cloud validation directory')
    if len(args.code_commit) != 40 or any(c not in '0123456789abcdef' for c in args.code_commit):
        raise ValueError('Bind a complete immutable code commit')
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    from qwen4_pixel.io import sha, write
    from qwen4_pixel.audit_trainability import read_headers
    from qwen4_pixel.checkpoint_candidate import serialized_spec, validate_parts, assemble_candidate
    from qwen4_pixel.ngram_checkpoint import export_fragment
    import torch
    from safetensors.torch import save_file
    torch.set_num_threads(1)
    started = time.time()
    root = args.plan.resolve().parent
    plan = json.loads(args.plan.read_text())
    model = root / plan['model_directory']
    complete = json.loads((model / 'model_snapshot_complete.json').read_text())
    if (complete['model_id'] != plan['model_id'] or complete['revision'] != plan['model_revision']
            or complete['weight_shards'] != 33 or len(complete['weight_files_sha256']) != 33):
        raise ValueError('Pinned model completion receipt differs')
    config = plan['sft']['cpu_capacity_audit']
    summary_path = root / config['output'] / 'summary.json'
    if sha(summary_path) != config['summary_sha256']:
        raise ValueError('Native CPU shape audit receipt differs')
    audit = json.loads(summary_path.read_text())
    scope = json.loads((summary_path.parent / 'native_meta_scope.json').read_text())
    if not audit['cpu_meta_scope_verified'] or scope['transformers'] != '5.26.0':
        raise ValueError('Verified native Transformers 5.26 meta schema is required')
    raw, logical = read_headers(model, complete)
    native = serialized_spec(scope['parameters'], logical, audit['native_ngram_parameter']['name'])
    for name, spec in native.items():
        if name not in raw or raw[name]['shape'] != spec['shape'] or raw[name]['dtype'] != spec['dtype']:
            raise ValueError('Current native serialized checkpoint header differs: ' + name)
    elements = sum(math.prod(spec['shape']) for spec in native.values())
    if elements != audit['native_parameter_elements']:
        raise ValueError('Serialized schema does not cover all native parameter elements')
    args.output.mkdir(parents=True)
    write(args.output / 'native_serialized_spec.json', native)
    fixture = args.output / 'tiny_fixture'
    fixture.mkdir()
    torch.manual_seed(541)
    cores = {'model.visual.projection.weight': torch.randn(2, 3).to(torch.bfloat16),
             'model.language.head.weight': torch.randn(4, 3).to(torch.bfloat16)}
    table = torch.randn(7, 3).to(torch.bfloat16)
    table_name = 'model.language.ngram_embedding.weight'
    parameters = {name: {'shape': list(value.shape)} for name, value in cores.items()}
    parameters[table_name] = {'shape': list(table.shape)}
    shapes = {name: {'shape': value['shape'], 'dtype': 'BF16'} for name, value in parameters.items()}
    spec = serialized_spec(parameters, shapes, table_name, pieces=4)
    save_file(cores, str(fixture / 'core.safetensors'))
    core = {'metadata': {'total_size': sum(v.numel() * v.element_size() for v in cores.values())},
            'weight_map': {name: 'core.safetensors' for name in cores},
            'files_sha256': {'core.safetensors': sha(fixture / 'core.safetensors')}}
    write(fixture / 'core.index.json', core)
    ngram = export_fragment(table, fixture, table_name, pieces=4, file_bytes=20,
                            prohibited_source_root=model)
    result = assemble_candidate(fixture, ['core.index.json', 'ngram.safetensors.index.json'], spec)
    candidate = json.loads((fixture / result['candidate_index']).read_text())
    if not candidate['metadata']['candidate_only'] or candidate['metadata']['full_model_checkpoint']:
        raise ValueError('Synthetic candidate was mislabeled as a full model checkpoint')
    rejections = []
    def reject(name, indexes, expected):
        output = fixture / (name + '.candidate.json')
        try:
            assemble_candidate(fixture, indexes, expected, name=output.name)
        except (ValueError, KeyError) as exc:
            if output.exists():
                raise AssertionError('Invalid input created a candidate output')
            rejections.append({'case': name, 'rejected': True, 'reason': str(exc)})
        else:
            raise AssertionError('Invalid input was accepted: ' + name)
    reject('missing_core', ['ngram.safetensors.index.json'], spec)
    bad = copy.deepcopy(ngram)
    bad['weight_map'].pop(next(iter(bad['weight_map'])))
    write(fixture / 'missing_table_piece.index.json', bad)
    reject('missing_table_piece', ['core.index.json', 'missing_table_piece.index.json'], spec)
    reject('duplicate_keys', ['core.index.json', 'core.index.json', 'ngram.safetensors.index.json'], spec)
    bad = copy.deepcopy(core)
    bad['files_sha256']['core.safetensors'] = '0' * 64
    write(fixture / 'wrong_hash.index.json', bad)
    reject('wrong_hash', ['wrong_hash.index.json', 'ngram.safetensors.index.json'], spec)
    bad = copy.deepcopy(spec)
    bad[next(iter(cores))]['shape'][0] += 1
    reject('wrong_shape', ['core.index.json', 'ngram.safetensors.index.json'], bad)
    bad = copy.deepcopy(spec)
    bad[next(iter(cores))]['dtype'] = 'F32'
    reject('wrong_dtype', ['core.index.json', 'ngram.safetensors.index.json'], bad)
    bad = copy.deepcopy(core)
    bad['metadata']['total_size'] += 1
    write(fixture / 'wrong_size.index.json', bad)
    reject('wrong_size', ['wrong_size.index.json', 'ngram.safetensors.index.json'], spec)
    bad = copy.deepcopy(core)
    bad['weight_map'] = {name: '../outside.safetensors' for name in cores}
    bad['files_sha256'] = {'../outside.safetensors': '0' * 64}
    write(fixture / 'path_escape.index.json', bad)
    reject('path_escape', ['path_escape.index.json', 'ngram.safetensors.index.json'], spec)
    save_file({**cores, 'unexpected.weight': torch.ones(1, dtype=torch.bfloat16)},
              str(fixture / 'extra_tensor.safetensors'))
    bad = copy.deepcopy(core)
    bad['weight_map'] = {name: 'extra_tensor.safetensors' for name in cores}
    bad['files_sha256'] = {'extra_tensor.safetensors': sha(fixture / 'extra_tensor.safetensors')}
    write(fixture / 'extra_tensor.index.json', bad)
    reject('unindexed_tensor', ['extra_tensor.index.json', 'ngram.safetensors.index.json'], spec)
    if torch.cuda.is_initialized() or list(args.output.rglob('checkpoint_complete.json')):
        raise ValueError('CPU validation initialized CUDA or wrote a completion marker')
    summary = {'passed': True, 'scope': 'CPU native export schema plus tiny candidate-index fixtures only',
               'code_commit': args.code_commit, 'model_id': plan['model_id'], 'model_revision': plan['model_revision'],
               'native_serialized_keys': len(native), 'native_parameter_elements': elements,
               'native_schema_matches_current_headers': True,
               'native_schema_sha256': sha(args.output / 'native_serialized_spec.json'),
               'tiny_candidate_tensors': result['tensor_count'], 'tiny_candidate_payload_bytes': result['total_size'],
               'rejection_cases': rejections, 'candidate_only': True,
               'pretrained_tensor_payload_loaded': False, 'pretrained_payload_hashes_recomputed': False,
               'benchmark_calls': 0, 'sft_launched': False, 'gpu_parameter_update_verified': None,
               'full_model_checkpoint_export_verified': False, 'full_gpu_runtime_integration_verified': False,
               'component_sha256': sha(CODE / 'qwen4_pixel/checkpoint_candidate.py'),
               'validator_sha256': sha(__file__), 'elapsed_seconds': time.time() - started}
    write(args.output / 'summary.json', summary)
    report = ('# Qwen4 checkpoint 候选索引 CPU 准备\n\n'
              f'固定代码：`{args.code_commit}`。原生序列化规格覆盖 {elements:,} 个参数元素、{len(native)} 个保存键，'
              '与当前固定模型的权重头部一致。原生参数规格来自已验证的 Transformers 5.26 meta 审核。\n\n'
              '小型 BF16 fixture 的核心参数与不等长 n-gram 保存块合并校验通过。'
              '缺核心、缺分块、重复键、错误哈希、错误形状、错误 dtype、错误字节总量、越界路径和未索引张量均在写候选索引前拒绝。\n\n'
              '输出仅为候选索引；没有写完整 checkpoint 标记，没有加载预训练张量、重新计算预训练 payload 哈希、'
              '执行 CUDA、发起模型调用或启动 SFT。实际训练器集成、完整模型导出、重新加载与一轮结果仍待验收。\n')
    (args.output / 'REPORT.md').write_text(report)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
