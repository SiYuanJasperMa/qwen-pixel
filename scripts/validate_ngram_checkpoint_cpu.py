"""Small CPU slices and fragment roundtrips; not full-model loading or export."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from qwen4_pixel.io import configure, sha, write


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--runtime', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Use a fresh validation evidence directory')
    os.environ.update(CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1')
    configure(args.runtime)
    import torch
    from qwen4_pixel.ngram_checkpoint import inspect_layout, load_rows, export_fragment
    torch.set_num_threads(1)
    base = args.plan.resolve().parent
    plan = json.loads(args.plan.read_text())
    model = base / plan['model_directory']
    audit = json.loads((base / plan['sft']['cpu_capacity_audit']['output'] / 'summary.json').read_text())
    spec = audit['native_ngram_parameter']
    started = time.time()
    # Completion identity and all 33 SHA receipts are checked before any tensor payload slice.
    layout = inspect_layout(model, spec['name'], spec['shape'],
                            expected_model_id=plan['model_id'], expected_revision=plan['model_revision'])
    args.output.mkdir(parents=True)
    original = (torch.arange(257 * 128).reshape(257, 128).float() / 100).to(torch.bfloat16)
    synthetic = args.output / 'synthetic_tensor_fragment'
    export_fragment(original, synthetic, spec['name'], pieces=17, file_bytes=8192,
                    prohibited_source_root=model)
    synthetic_layout = inspect_layout(synthetic, spec['name'], list(original.shape),
                                      index_name='ngram.safetensors.index.json')
    assert torch.equal(load_rows(synthetic_layout, 0, 257), original)
    for low, high in [(0, 5), (14, 35), (250, 257), (2, 2)]:
        assert torch.equal(load_rows(synthetic_layout, low, high), original[low:high])
    rejected = False
    try:
        inspect_layout(synthetic, spec['name'], [258, 128], index_name='ngram.safetensors.index.json')
    except ValueError:
        rejected = True
    assert rejected
    part_boundary = layout['parts'][0]['row_end']
    rank_boundary = layout['shape'][0] // plan['gpu_count']
    ranges = [(0, 3), (part_boundary - 2, part_boundary + 3),
              (rank_boundary - 2, rank_boundary + 3), (layout['shape'][0] - 3, layout['shape'][0])]
    cases, bytes_loaded = [], 0
    for index, (low, high) in enumerate(ranges):
        value = load_rows(layout, low, high)
        assert value.device.type == 'cpu' and value.dtype == torch.bfloat16
        assert torch.isfinite(value.float()).all()
        output = args.output / f'real_sample_fragment_{index}'
        fragment = export_fragment(value, output, spec['name'], pieces=3, file_bytes=512,
                                   prohibited_source_root=model)
        rebound = inspect_layout(output, spec['name'], list(value.shape),
                                 index_name='ngram.safetensors.index.json')
        restored = load_rows(rebound, 0, value.shape[0])
        assert torch.equal(value, restored) and fragment['metadata']['full_model_checkpoint'] is False
        bytes_loaded += value.numel() * value.element_size()
        cases.append({'row_start': low, 'row_end': high, 'rows': value.shape[0],
                      'dtype': str(value.dtype), 'bitwise_roundtrip_equal': True,
                      'sample_sha256': sha(output / 'ngram.safetensors.index.json')})
    assert not torch.cuda.is_initialized()
    summary = {'passed': True, 'scope': 'CPU tensor I/O and tiny real pretrained ngram samples only',
               'model_id': plan['model_id'], 'model_revision': plan['model_revision'],
               'complete_33_shard_receipt_verified_before_tensor_read': True,
               'logical_shape': layout['shape'], 'serialized_parts': len(layout['parts']),
               'real_source_sample_cases': cases, 'real_payload_sample_bytes': bytes_loaded,
               'synthetic_full_tensor_roundtrip': True, 'wrong_shape_rejected': True,
               'qwen_model_forward_calls': 0, 'benchmark_calls': 0, 'sft_launched': False,
               'full_model_checkpoint_export_verified': False, 'native_full_model_integrated': False,
               'gpu_validation': None, 'code_commit': CODE.name,
               'loader_sha256': sha(CODE / 'qwen4_pixel/ngram_checkpoint.py'),
               'validator_sha256': sha(__file__), 'elapsed_seconds': time.time() - started}
    write(args.output / 'summary.json', summary)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
