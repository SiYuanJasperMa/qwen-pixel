"""Untuned Qwen: one image, one greedy completion, and source-only execution."""
import os
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'
import sys
sys.dont_write_bytecode = True
import argparse
import hashlib
import json
from pathlib import Path
import time
from runtime_bootstrap import configure

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--model-id', required=True)
    p.add_argument('--revision', required=True)
    p.add_argument('--stage', choices=['Base', 'post-trained'], required=True)
    p.add_argument('--tasks', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--gpu', type=int, required=True)
    p.add_argument('--max-new-tokens', type=int, default=8192)
    p.add_argument('--weight-manifest', required=True)
    args = p.parse_args()
    configure()
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    if (Path(args.model) / 'adapter_config.json').exists():
        raise RuntimeError('Untuned baseline cannot auto-load a fine-tuning adapter')
    manifest = json.loads(Path(args.weight_manifest).read_text())
    if manifest['model_id'] != args.model_id or manifest['revision'] != args.revision:
        raise RuntimeError('Official weight manifest does not match requested model')
    for file in manifest['files']:
        path = Path(file['path'])
        if path.stat().st_size != file['bytes']:
            raise RuntimeError('Cached shard size does not match official release')
        checksum = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(16 * 1024**2), b''):
                checksum.update(block)
        if checksum.hexdigest() != file['sha256']:
            raise RuntimeError('Cached checkpoint shard SHA256 mismatch: ' + path.name)
        print('WEIGHT_VERIFIED ' + path.name, flush=True)
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from api_probe import SYSTEM, PROMPT, parse_answer, audit, run_code
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(x) for x in Path(args.tasks).read_text().splitlines()]
    torch.manual_seed(42)
    started = time.monotonic()
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True, max_pixels=1048576)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={'': 'cuda:0'},
        attn_implementation='sdpa', local_files_only=True,
    ).eval()
    identity = {
        'model_id': args.model_id, 'model_revision': args.revision,
        'starting_stage': args.stage, 'image_edit_SFT_adapter_loaded': False,
        'model_class': type(model).__name__, 'processor_class': type(processor).__name__,
        'parameters': model.num_parameters(), 'torch': torch.__version__,
        'dtype': 'bfloat16', 'attention': 'sdpa', 'thinking': False,
        'max_new_tokens': args.max_new_tokens, 'image_max_pixels': 1048576,
        'decoding': 'greedy', 'gpu': args.gpu,
        'load_seconds': time.monotonic() - started,
        'task_sha256': hashlib.sha256(Path(args.tasks).read_bytes()).hexdigest(),
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'prompt_sha256': hashlib.sha256((SYSTEM + PROMPT).encode()).hexdigest(),
        'all_checkpoint_shards_match_official_SHA256': True,
        'weight_manifest_sha256': hashlib.sha256(Path(args.weight_manifest).read_bytes()).hexdigest(),
    }
    (out / 'model_ready.json').write_text(json.dumps(identity, indent=2) + '\n')
    print('MODEL_READY ' + json.dumps(identity), flush=True)
    eos = model.generation_config.eos_token_id
    eos = eos if isinstance(eos, list) else [eos]
    eos += [processor.tokenizer.eos_token_id, processor.tokenizer.convert_tokens_to_ids('<|im_end|>')]
    eos = sorted({x for x in eos if isinstance(x, int) and x >= 0})
    counts = {'scheduled': len(rows), 'attempted': 0, 'parsed': 0, 'executed': 0, 'errors': 0}
    for task in rows:
        folder = out / 'cases' / task['id']
        folder.mkdir(parents=True, exist_ok=True)
        record_path = folder / 'result.json'
        if record_path.exists():
            raise RuntimeError('Existing attempts must be reconciled before relaunch; no silent rerun')
        if hashlib.sha256(Path(task['image']).read_bytes()).hexdigest() != task['source_sha256']:
            raise RuntimeError('Benchmark source identity mismatch')
        image = Image.open(task['image']).convert('RGB')
        messages = [
            {'role': 'system', 'content': [{'type': 'text', 'text': SYSTEM}]},
            {'role': 'user', 'content': [
                {'type': 'text', 'text': PROMPT.format(instruction=task['instruction'])},
                {'type': 'image', 'image': image},
            ]},
        ]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        before = time.monotonic()
        result = {'case_id': task['id'], 'source_group': task['source_group'],
                  'source_sha256': task['source_sha256'], 'instruction': task['instruction'],
                  'edit_type': task['edit_type'], 'identity': identity,
                  'parsed': False, 'executed': False, 'status': 'pending'}
        try:
            inputs = processor(text=[text], images=[image], return_tensors='pt').to('cuda:0')
            n = inputs.input_ids.shape[1]
            torch.cuda.reset_peak_memory_stats()
            with torch.inference_mode():
                ids = model.generate(**inputs, max_new_tokens=args.max_new_tokens,
                                     do_sample=False, use_cache=True, eos_token_id=eos,
                                     pad_token_id=processor.tokenizer.pad_token_id or eos[0])
            tokens = ids[0, n:].tolist()
            visible = processor.tokenizer.decode(tokens, skip_special_tokens=True)
            result.update(prompt_tokens=n, completion_tokens=len(tokens),
                          finished=bool(tokens and tokens[-1] in eos),
                          generation_seconds=time.monotonic() - before,
                          peak_memory_GiB=torch.cuda.max_memory_allocated()/2**30)
            (folder / 'visible_answer.txt').write_text(visible)
            if not result['finished']:
                result['status'] = 'output_truncated'
            else:
                answer = parse_answer(visible)
                result['parsed'] = True
                (folder / 'answer.json').write_text(json.dumps(answer, ensure_ascii=False, indent=2))
                audit(answer['executable_code'])
                (folder / 'program.py').write_text(answer['executable_code'])
                execution = run_code(answer['executable_code'], Path(task['image']), folder / 'edited.png')
                result['execution'] = execution
                result['executed'] = execution['status'] == 'passed'
                result['status'] = 'executed_pending_image_judge' if result['executed'] else 'execution_failure'
        except Exception as exc:
            result.update(status='parse_or_dependency_failure' if result['parsed'] else 'generation_or_parse_failure',
                          error_type=type(exc).__name__, error=str(exc)[:1200])
        result['total_seconds'] = time.monotonic() - before
        counts['attempted'] += 1
        counts['parsed'] += int(result['parsed'])
        counts['executed'] += int(result['executed'])
        counts['errors'] += int(not result['executed'])
        record_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
        (out / 'progress.json').write_text(json.dumps(counts, indent=2) + '\n')
        print(json.dumps({k: result.get(k) for k in ['case_id', 'status', 'generation_seconds', 'completion_tokens']}), flush=True)
        if 'completion_tokens' not in result:
            raise RuntimeError('Native generation failed before a response; diagnose infrastructure before continuing')
    (out / 'completed.json').write_text(json.dumps(counts, indent=2) + '\n')

if __name__ == '__main__':
    main()
