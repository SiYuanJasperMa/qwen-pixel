"""One short, training-input-only native diagnostic; never a benchmark score."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--max-new-tokens', type=int, default=32)
    parser.add_argument('--gpu-count', type=int, choices=(1, 2), default=1)
    parser.add_argument('--task-id')
    parser.add_argument('--cache-only', action='store_true')
    args = parser.parse_args()
    plan = json.loads(Path(args.plan).read_text())
    if not 1 <= args.max_new_tokens <= 64:
        raise ValueError('This diagnostic is bounded to 64 tokens')
    import torch
    from peft import PeftModel
    from swift.model import get_model_processor
    from qwen4_pixel.io import encode, write
    started = time.monotonic()
    model, processor = get_model_processor(
        plan['model'], torch_dtype=torch.bfloat16,
        device_map='cuda:0' if args.gpu_count == 1 else 'auto',
        max_memory=None if args.gpu_count == 1 else {index: '45GiB' for index in range(args.gpu_count)},
        model_type='qwen4_moe', attn_impl='sdpa', experts_impl='grouped_mm',
        load_model=True, download_model=False, max_model_len=16384)
    model = PeftModel.from_pretrained(model, plan['adapter'], is_trainable=False)
    model.eval().requires_grad_(False)
    processor.image_processor.size = {'shortest_edge': 262144, 'longest_edge': 262144}
    rows = [json.loads(line) for line in Path(plan['data']).read_text().splitlines()]
    raw = next(row for row in rows if json.loads(row['solution'])['id'] == args.task_id) if args.task_id else rows[0]
    task = json.loads(raw['solution'])
    assert task['split'] == 'train' and task['no_target_input'] is True
    content = raw['messages'][1]['content']
    if not isinstance(content, str):
        raise ValueError('Expected the preserved SFT text prompt')
    row = {'system': raw['messages'][0]['content'], 'image': task['image'],
           'instruction': content.replace('<image>', '').strip()}
    inputs = encode(processor, row, max_length=16384)
    inputs = {k: v.to('cuda:0') if hasattr(v, 'to') else v for k, v in inputs.items()}
    loaded = time.monotonic()
    result = {'scope': 'short native diagnostic on one RFT training input; not benchmark evaluation',
              'source_step': 4500, 'task_id': task['id'], 'gpu_count': args.gpu_count,
              'ngram_embedding_cpu_offload': os.environ.get('NGRAM_EMBEDDING_CPU_OFFLOAD') == '1',
              'decode': 'greedy', 'input_tokens': inputs['input_ids'].shape[1],
              'max_new_tokens': args.max_new_tokens, 'load_seconds': loaded - started, 'runs': []}
    for experts in ('eager', 'grouped_mm'):
        model.get_base_model().set_experts_implementation(experts)
        actual = getattr(model.get_base_model().config.text_config, '_experts_implementation', None)
        for use_cache in ((True,) if args.cache_only else (True, False)):
            before = time.monotonic()
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                generated = model.generate(**inputs, do_sample=False, use_cache=use_cache,
                                           max_new_tokens=args.max_new_tokens)
            tokens = generated[0, inputs['input_ids'].shape[1]:].tolist()
            text = processor.tokenizer.decode(tokens, skip_special_tokens=False)
            result['runs'].append({'experts': experts, 'actual_experts': actual, 'use_cache': use_cache,
                                   'output_tokens': len(tokens), 'text': text,
                                   'decode_seconds': time.monotonic() - before})
            result['cuda_peak_gib'] = torch.cuda.max_memory_allocated() / 1024 ** 3
            write(args.output, result)
            print(json.dumps(result['runs'][-1], ensure_ascii=False), flush=True)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
