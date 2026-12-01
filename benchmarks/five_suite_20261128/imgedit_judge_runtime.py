"""Official ImgEdit-Judge weights, preprocessing, prompts and score averaging."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

MIN_PIXELS, MAX_PIXELS = 1016064, 1354752
REVISION = 'f8de753484a2b6bd37f135fd20d308b66b09a523'


def json_ready(value):
    if isinstance(value, dict):
        return {key: json_ready(item) for key, item in value.items()}
    if isinstance(value, (set, frozenset)):
        return [json_ready(item) for item in sorted(value)]
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    return value


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 ** 2), b''):
            digest.update(block)
    return digest.hexdigest()


def load(base, device):
    os.environ['QWEN_PIXEL_RUNTIME_ROOT'] = str(base)
    from runtime_bootstrap import configure
    configure()
    import torch
    import transformers
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    root = base / 'training_assets/imgedit_judge'
    manifest_path = root / 'verified_manifest.json'
    assets = json.loads(manifest_path.read_text())
    if assets['status'] != 'assets_verified_not_loaded' or assets['revision'] != REVISION:
        raise ValueError('Pinned official ImgEdit Judge assets are not verified')
    for item in assets['files']:
        path = root / item['file']
        if path.stat().st_size != item['bytes'] or sha(path) != item['sha256']:
            raise ValueError('Verified judge asset changed')
    sources = base / 'official_sources/imgedit_official_metric_sources_v2'
    source_manifest = json.loads((sources / 'source.json').read_text())
    for item in source_manifest['files']:
        if sha(sources / item['file']) != item['sha256']:
            raise ValueError('Pinned official benchmark code changed')
    prompts_path = sources / 'prompts.json'
    prompts = json.loads(prompts_path.read_text())
    freeze = json.loads((base / 'inputs/imgedit_singleturn/manifest.json').read_text())
    if sha(prompts_path) != freeze['official_rubric_sha256']:
        raise ValueError('Official rubric differs from the frozen benchmark rubric')
    modules = []
    for name in ['step1_get_avgscore.py', 'step2_typescore.py']:
        spec = importlib.util.spec_from_file_location('official_' + name.removesuffix('.py'), sources / name)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        modules.append(module)
    model, info = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        assets['model_path'], local_files_only=True, dtype=torch.bfloat16,
        attn_implementation='sdpa', device_map=device, output_loading_info=True)
    info = json_ready(info)
    if any(info.get(key) for key in ['missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs']):
        raise ValueError('Official judge tensors were not loaded exactly: ' + str(info)[:1000])
    model.eval()
    print(json.dumps({'IMGEDIT_JUDGE_WEIGHTS_LOADED': True, 'loading_info': info,
                      'device': str(model.device)}), flush=True)
    processor = AutoProcessor.from_pretrained(assets['model_path'], local_files_only=True,
                                             min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
    image_processor = processor.image_processor
    size = image_processor.size
    actual_min = getattr(image_processor, 'min_pixels', None) or size.get('shortest_edge')
    actual_max = getattr(image_processor, 'max_pixels', None) or size.get('longest_edge')
    if actual_min != MIN_PIXELS or actual_max != MAX_PIXELS:
        raise ValueError('Author-recommended judge pixel bounds did not load')
    identity = {'protocol': 'imgedit_official_judge_pinned_basic_rubric_v1',
                'judge': 'official ImgEdit-Judge', 'model_revision': REVISION,
                'assets_manifest_sha256': sha(manifest_path), 'official_rubric_sha256': sha(prompts_path),
                'official_source_commit': source_manifest['commit'],
                'official_average_sha256': sha(sources / 'step1_get_avgscore.py'),
                'official_type_average_sha256': sha(sources / 'step2_typescore.py'),
                'runtime_helper_sha256': sha(Path(__file__)), 'torch': str(torch.__version__),
                'transformers': str(transformers.__version__), 'dtype': 'bfloat16',
                'device': str(model.device), 'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
                'attention': 'SDPA; author example uses FlashAttention2',
                'min_pixels': MIN_PIXELS, 'max_pixels': MAX_PIXELS,
                'input_order': 'official prompt text, source image, edited image; no target',
                'max_new_tokens': 2048, 'seed': 42,
                'generation_config': model.generation_config.to_dict(),
                'comparison_scope': 'author-released local judge and official Basic rubric; alternate evaluator to paper GPT-4o, not identical leaderboard numbers',
                'model_parameter_count': sum(p.numel() for p in model.parameters()),
                'loading_info': info}
    return model, processor, prompts, modules[0], modules[1], identity


def evaluate(model, processor, prompts, average, source, output, task):
    import torch
    from PIL import Image
    prompt = prompts[task['edit_type']].replace('<edit_prompt>', task['instruction'])
    with Image.open(source) as a, Image.open(output) as b:
        images = [a.convert('RGB'), b.convert('RGB')]
    messages = [{'role': 'user', 'content': [{'type': 'text', 'text': prompt},
                {'type': 'image', 'image': images[0]}, {'type': 'image', 'image': images[1]}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=images, padding=True, return_tensors='pt')
    areas = [int(row[1]) * int(row[2]) * 14 ** 2 for row in inputs['image_grid_thw']]
    if any(not MIN_PIXELS <= area <= MAX_PIXELS for area in areas):
        raise ValueError('Actual vision input violates the official pixel bounds')
    inputs = inputs.to(model.device)
    torch.manual_seed(42)
    with torch.inference_mode():
        generated = model.generate(**inputs, max_new_tokens=2048)
    tokens = generated[0, inputs['input_ids'].shape[1]:]
    reply = processor.tokenizer.decode(tokens, skip_special_tokens=True)
    grades = []
    for line in reply.splitlines():
        parts = line.strip().split(': ')
        if len(parts) == 2 and parts[1].isdigit():
            grades.append({'label': parts[0], 'score': int(parts[1])})
    valid = len(grades) == 3 and all(1 <= r['score'] <= 5 for r in grades)
    score = average.extract_scores_and_average(reply) if valid else None
    return {'status': 'computed' if score is not None else 'judge_parse_pending',
            'reply': reply, 'grades': grades, 'mean_score': score,
            'source_sha256': sha(source), 'output_sha256': sha(output),
            'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(),
            'input_tokens': int(inputs['input_ids'].shape[1]), 'output_tokens': int(tokens.numel()),
            'image_grid_thw': inputs['image_grid_thw'].cpu().tolist(), 'vision_pixels': areas,
            'second_third_exceed_first': valid and any(r['score'] > grades[0]['score'] for r in grades[1:]),
            'aggregation': 'original parser: round(mean of three integer grades, 2); no score clamp'}
