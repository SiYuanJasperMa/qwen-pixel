"""Check the recipe runtime and generate once from a synthetic RGB image."""
import argparse
import json
import os
from pathlib import Path
import time


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--runtime', type=Path, required=True)
    p.add_argument('--mode', choices=['imports', 'generate'], required=True)
    p.add_argument('--tensor-parallel', type=int, default=8)
    args = p.parse_args()
    assert str(args.runtime.resolve()).startswith('/mnt/bn/')
    args.runtime.mkdir(parents=True, exist_ok=True)
    state = {'stage': 'imports', 'started_at': time.time(), 'mode': args.mode}

    def save(**values):
        state.update(values, updated_at=time.time())
        target = args.runtime / 'state.json'
        temporary = target.with_suffix('.tmp')
        temporary.write_text(json.dumps(state, indent=2) + '\n')
        temporary.replace(target)
        print(json.dumps(values), flush=True)

    save()
    import torch
    if args.mode == 'imports':
        x = torch.ones(1, device='cuda')
        save(stage='cuda_verified', torch=str(torch.__version__), cuda=torch.version.cuda,
             device=torch.cuda.get_device_name(), capability=torch.cuda.get_device_capability(),
             visible_gpus=torch.cuda.device_count(), tensor=float(x.item()))
        del x
    else:
        # CUDA was checked separately. Keep this parent uninitialized so vLLM
        # can fork workers instead of repeating cold imports in eight spawns.
        save(torch=str(torch.__version__), cuda=torch.version.cuda)
    import vllm
    from vllm.model_executor.models import ModelRegistry
    arch = 'Qwen4MoeForConditionalGeneration'
    assert arch in ModelRegistry.get_supported_archs()
    save(stage='imports_complete', vllm=vllm.__version__, architecture=arch)
    if args.mode == 'imports':
        save(stage='complete', completed_at=time.time())
        return
    receipt = json.loads((args.model / 'model_snapshot_complete.json').read_text())
    assert receipt['revision'] == '849378c8db0d4537b7c6731738147378729d8920'
    assert receipt['weight_shards'] == 33 and len(receipt['weight_files_sha256']) == 33
    from PIL import Image
    from vllm import LLM, SamplingParams
    from transformers import AutoProcessor
    save(stage='loading_model', model=str(args.model), tensor_parallel=args.tensor_parallel)
    engine = LLM(model=str(args.model), trust_remote_code=True, dtype='bfloat16',
                 tensor_parallel_size=args.tensor_parallel, max_model_len=16384,
                 gpu_memory_utilization=.85, max_num_seqs=4,
                 max_num_batched_tokens=4096, enforce_eager=True,
                 kv_cache_dtype='auto', attention_config={'indexer_kv_dtype': 'bf16'},
                 enable_prefix_caching=True, generation_config='vllm', seed=42,
                 limit_mm_per_prompt={'image': 1, 'video': 0},
                 mm_processor_kwargs={'size': {'shortest_edge': 262144, 'longest_edge': 262144}})
    processor = AutoProcessor.from_pretrained(str(args.model), trust_remote_code=True)
    processor.image_processor.size = {'shortest_edge': 262144, 'longest_edge': 262144}
    image = Image.new('RGB', (224, 224), (255, 0, 0))
    messages = [{'role': 'user', 'content': [
        {'type': 'image', 'image': image},
        {'type': 'text', 'text': 'What color fills this image? Answer with one word.'}]}]
    ids = processor.apply_chat_template(messages, tokenize=True, return_dict=False,
        add_generation_prompt=True, tools=[], reasoning_effort='off', preserve_thinking=True)
    expanded = processor.apply_chat_template(messages, tokenize=True, return_dict=True,
        return_tensors='pt', add_generation_prompt=True, tools=[],
        reasoning_effort='off', preserve_thinking=True)['input_ids'][0].tolist()
    save(stage='model_ready', model_ready_at=time.time(), native_input_tokens=len(expanded))
    start = time.time()
    result = engine.generate([{'prompt_token_ids': ids, 'multi_modal_data': {'image': image}}],
        SamplingParams(temperature=0, top_p=1, n=1, max_tokens=32, seed=42,
                       skip_special_tokens=False), use_tqdm=False)[0]
    assert list(result.prompt_token_ids) == expanded, 'Multimodal token stream differs from native encoder'
    output = result.outputs[0]
    save(stage='complete', generated_text=output.text, output_tokens=len(output.token_ids),
         native_input_match=True, generate_seconds=time.time()-start,
         finish_reason=output.finish_reason, completed_at=time.time())


if __name__ == '__main__':
    main()
