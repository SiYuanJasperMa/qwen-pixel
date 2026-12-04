"""Native Qwen4 meta structure on eight CPU ranks; no weights or model forward."""
import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import socket
import sys
import time

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from qwen4_pixel.io import configure, sha, write


def worker(rank, world, port, model_path, parameter_name, expected_total, output):
    import torch
    import torch.distributed as dist
    import transformers
    from transformers import AutoConfig, Qwen4MoeForConditionalGeneration
    from qwen4_pixel.row_sharded_embedding import row_range, attach_row_shard
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=f'tcp://127.0.0.1:{port}', rank=rank,
                            world_size=world, timeout=timedelta(seconds=240))
    config = AutoConfig.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    config._attn_implementation = 'sdpa'
    with torch.device('meta'):
        model = Qwen4MoeForConditionalGeneration(config)
        model.to(dtype=torch.bfloat16)
    before = dict(model.named_parameters())
    before_shapes = {name: tuple(value.shape) for name, value in before.items()}
    original = before[parameter_name]
    rows, dim = original.shape
    start, end = row_range(rows, world, rank)
    owned = torch.empty((end - start, dim), device='meta', dtype=original.dtype)
    replacement = attach_row_shard(model, parameter_name, owned)
    after = dict(model.named_parameters())
    assert before.keys() == after.keys()
    assert all(tuple(value.shape) == before_shapes[name] for name, value in after.items()
               if name != parameter_name)
    assert all(value.is_meta and value.requires_grad for value in after.values())
    total_before = sum(value.numel() for value in before.values())
    assert total_before == expected_total
    local_ngram = replacement.weight.numel()
    global_ngram = torch.tensor(local_ngram, dtype=torch.int64)
    dist.all_reduce(global_ngram)
    core_before = total_before - original.numel()
    core_after = sum(value.numel() for name, value in after.items() if name != parameter_name)
    assert core_before == core_after and core_after + global_ngram.item() == expected_total
    vision_before = sum(value.numel() for name, value in before.items() if 'visual' in name or 'vision' in name)
    vision_after = sum(value.numel() for name, value in after.items() if 'visual' in name or 'vision' in name)
    assert vision_before == vision_after and vision_after > 0
    assert not torch.cuda.is_initialized()
    result = {'rank': rank, 'passed': True, 'model_class': type(model).__name__,
              'transformers': transformers.__version__, 'torch': str(torch.__version__),
              'row_start': start, 'row_end': end, 'local_ngram_elements': local_ngram,
              'global_ngram_elements': global_ngram.item(), 'global_parameter_elements': expected_total,
              'vision_parameter_elements': vision_after, 'parameter_names_preserved': True,
              'other_shapes_preserved': True, 'all_parameters_meta_and_declared_trainable': True,
              'checkpoint_tensor_payload_loaded': False, 'qwen_forward_calls': 0,
              'gpu_model_execution': False, 'trainer_constructed': False,
              'replacement_module_must_be_ignored_by_core_dp_sharding': True}
    write(Path(output) / f'rank_{rank}.json', result)
    dist.barrier()
    dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--runtime', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise ValueError('Use a fresh meta structure verification output')
    os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                      GLOO_SOCKET_IFNAME='lo', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    configure(a.runtime)
    base = a.plan.resolve().parent
    plan = json.loads(a.plan.read_text())
    model_path = base / plan['model_directory']
    complete = json.loads((model_path / 'model_snapshot_complete.json').read_text())
    assert complete['model_id'] == plan['model_id'] and complete['revision'] == plan['model_revision']
    assert complete['weight_shards'] == 33 and len(complete['weight_files_sha256']) == 33
    audit = json.loads((base / plan['sft']['cpu_capacity_audit']['output'] / 'summary.json').read_text())
    assert audit['cpu_meta_scope_verified'] is True
    a.output.mkdir(parents=True)
    with socket.socket() as listener:
        listener.bind(('127.0.0.1', 0))
        port = listener.getsockname()[1]
    import torch.multiprocessing as mp
    started = time.time()
    mp.spawn(worker, args=(8, port, str(model_path), audit['native_ngram_parameter']['name'],
                          audit['native_parameter_elements'], str(a.output)), nprocs=8, join=True)
    ranks = [json.loads((a.output / f'rank_{r}.json').read_text()) for r in range(8)]
    assert all(r['passed'] for r in ranks)
    summary = {'passed': True, 'scope': 'Native Qwen4 meta structure only; not runtime trainer integration',
               'model_id': plan['model_id'], 'model_revision': plan['model_revision'],
               'world_size': 8, 'rank_reports': len(ranks),
               'global_parameter_elements': audit['native_parameter_elements'],
               'global_ngram_elements': audit['native_ngram_parameter']['elements'],
               'parameter_names_and_other_shapes_preserved': True,
               'vision_parameters_preserved': True, 'all_parameters_meta_and_declared_trainable': True,
               'checkpoint_tensor_payload_loaded': False, 'qwen_forward_calls': 0,
               'benchmark_calls': 0, 'trainer_constructed': False, 'sft_launched': False,
               'full_gpu_runtime_integration_verified': False, 'gpu_parameter_update_verified': None,
               'code_commit': CODE.name, 'component_sha256': sha(CODE / 'qwen4_pixel/row_sharded_embedding.py'),
               'validator_sha256': sha(__file__), 'elapsed_seconds': time.time() - started}
    write(a.output / 'summary.json', summary)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
