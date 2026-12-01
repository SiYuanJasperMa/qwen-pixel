"""Pinned GEdit Q evaluator: official SC/PQ prompts and saved single replies."""
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import time


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def dimensions(size):
    ratio = size[0] / size[1]
    width = math.sqrt(512 * 512 * ratio)
    return int(width), int(width / ratio)


def parse_scores(reply, parser):
    value = parser(reply, give_up_parsing=False)
    scores = value.get('score') if isinstance(value, dict) else None
    if (not isinstance(scores, list) or len(scores) != 2 or
            any(type(x) not in (int, float) or not math.isfinite(x) or not 0 <= x <= 10 for x in scores)):
        return None
    return value


class Evaluator:
    def __init__(self, project, model_path, out):
        self.base = Path(project) / 'benchmarks/five_suite_20261128'
        self.out = Path(out)
        model_path = Path(model_path)
        os.environ['HF_HOME'] = str(self.base / 'runtime/gedit_awq_v3/hf')
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TRITON_CACHE_DIR'] = str(self.base / 'runtime/gedit_awq_v3/triton')
        os.environ['TORCH_EXTENSIONS_DIR'] = str(self.base / 'runtime/gedit_awq_v3/torch_extensions')
        os.environ['CUDA_CACHE_PATH'] = str(self.base / 'runtime/gedit_awq_v3/cuda_cache')
        receipt = read(self.base / 'runs/gedit_qwen72_download_readback_cycle8.json')
        manifest = model_path / 'verified_manifest.json'
        if receipt['status'] != 'passed' or receipt['manifest_sha256'] != sha(manifest):
            raise ValueError('Official AWQ weights are not bound to the verified download')
        official = self.base / 'official_sources/gedit_official_metric_sources'
        frozen = read(official / 'source_manifest_v2.json')
        for row in frozen['files']:
            if sha(official / row['file']) != row['sha256']:
                raise ValueError('Official GEdit source changed')
        def load_module(name, file):
            spec = importlib.util.spec_from_file_location(name, file)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module
        prompts = load_module('frozen_vie_prompts', official / 'GEdit-Bench/viescore/vie_prompts.py')
        utils = load_module('frozen_vie_parser', official / 'GEdit-Bench/viescore/utils.py')
        self.parser = utils.mllm_output_to_dict
        self.SC = '\n'.join([prompts._context_no_delimit, prompts._prompts_0shot_two_image_edit_rule,
                              prompts._prompts_0shot_tie_rule_SC])
        self.PQ = '\n'.join([prompts._context_no_delimit, prompts._prompts_0shot_rule_PQ])
        self.generation = {'max_new_tokens': 512, 'num_beams': 1, 'do_sample': False,
                           'temperature': 0.1, 'top_p': None}
        import torch
        import transformers
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, AutoConfig
        verified_runtime = read(self.base / 'runtime/gedit_awq_v3/passed.json')
        if (str(torch.__version__) != verified_runtime['versions']['torch']
                or transformers.__version__ != verified_runtime['versions']['transformers']):
            raise ValueError('Actual evaluator process imported a different runtime than its verified isolated environment')
        self.torch = torch
        config = AutoConfig.from_pretrained(str(model_path), local_files_only=True)
        index = read(model_path / 'model.safetensors.index.json')['weight_map']
        quantization = dict(config.quantization_config)
        exclusions = list(quantization.get('modules_to_not_convert') or [])
        # The source index has a dense head. Preserve it instead of asking
        # the older loader for nonexistent lm_head.qweight/qzeros/scales.
        if 'lm_head.weight' in index and not any(key.startswith('lm_head.q') for key in index):
            if 'lm_head' not in exclusions:
                exclusions.append('lm_head')
        quantization['modules_to_not_convert'] = exclusions
        config.quantization_config = quantization
        self.identity = {'protocol': 'official_gedit_qwen72_awq_sc_pq_v1',
            'model_repo': receipt['repo'], 'model_revision': receipt['revision'],
            'weights_manifest_sha256': sha(manifest), 'official_source_sha256': sha(official / 'source_manifest_v2.json'),
            'runtime_script_sha256': sha(Path(__file__)), 'torch': str(torch.__version__),
            'transformers': transformers.__version__, 'dtype': 'float16',
            'resolved_modules_to_not_convert': exclusions,
            'dense_head_loading_reason': 'Official source index stores lm_head.weight, so keep the original dense output head.',
            'SC_prompt_sha256': hashlib.sha256(self.SC.encode()).hexdigest(),
            'PQ_prompt_sha256': hashlib.sha256(self.PQ.encode()).hexdigest(),
            'generation': self.generation, 'seed': 42, 'image_area': 262144,
            'model_loaded': False, 'editing_model_calls': 0,
            'version_difference': 'Released transformers4.51.3; original YAML4.52.0.dev0 has no fixed commit.',
            'input_scope': 'Frozen benchmark source RGB and original saved output; original aspect ratio, each resized to approximately512² area',
            'comparison_scope': 'Author weights/rubrics/formulas with declared runtime and frozen-input preprocessing; not an exact original leaderboard reproduction'}
        path = self.out / 'identity.json'
        if path.exists() and read(path) != self.identity:
            raise ValueError('Evaluator output belongs to another implementation or model')
        write(path, self.identity)
        self.model, info = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            str(model_path), torch_dtype=torch.float16, device_map='auto',
            local_files_only=True, output_loading_info=True, config=config)
        if any(info.get(k) for k in ['missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs']):
            write(self.out / 'loading_failure.json', {k: list(info.get(k, [])) for k in info})
            raise ValueError('Official AWQ tensors did not load cleanly')
        self.model.eval()
        self.processor = AutoProcessor.from_pretrained(str(model_path), local_files_only=True)
        quantized = sum(hasattr(module, 'qweight') for _, module in self.model.named_modules())
        if quantized == 0:
            raise ValueError('No AWQ quantized linear layers actually loaded')
        self.ready = {**self.identity, 'model_loaded': True, 'loaded_at': time.time(),
                      'awq_linear_modules': quantized, 'loading_info': {k: list(v) for k, v in info.items()},
                      'devices': {k: str(v) for k, v in self.model.hf_device_map.items()}}
        write(self.out / 'model_ready.json', self.ready)
        print(json.dumps({'MODEL_READY': True, 'awq_linear_modules': quantized, 'devices': self.ready['devices']}), flush=True)

    def evaluate(self, task, output, label):
        from PIL import Image
        import numpy as np
        from qwen_vl_utils import process_vision_info
        source, output = Path(task['image']), Path(output)
        if sha(source) != task['source_sha256']:
            raise ValueError('Frozen source image changed')
        with Image.open(source) as im:
            original = im.convert('RGB')
        with Image.open(output) as im:
            edited = im.convert('RGB')
        source_size, output_size = list(original.size), list(edited.size)
        original = original.resize(dimensions(original.size))
        edited = edited.resize(dimensions(edited.size))
        binding = {'case_id': task['id'], 'source_sha256': sha(source), 'output_sha256': sha(output),
                   'instruction': task['instruction'], 'protocol': self.identity['protocol'],
                   'native_source_size': source_size, 'native_output_size': output_size,
                   'scoring_source_size': list(original.size), 'scoring_output_size': list(edited.size)}
        pairs = [('SC', [original, edited], self.SC.replace('<instruction>', task['instruction'])),
                 ('PQ', [edited], self.PQ)]
        values, calls = {}, []
        for kind, images, prompt in pairs:
            expected = {**binding, 'kind': kind, 'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest()}
            completed = self.out / 'completed_replies' / (label + '_' + kind + '.json')
            if completed.exists():
                saved = read(completed)
                if any(saved.get(k) != v for k, v in expected.items()):
                    raise ValueError('Stored evaluator reply input changed')
            else:
                random.seed(42)
                np.random.seed(42)
                self.torch.manual_seed(42)
                self.torch.cuda.manual_seed_all(42)
                messages = [{'role': 'user', 'content': [*({'type': 'image', 'image': im} for im in images),
                                                        {'type': 'text', 'text': prompt}]}]
                text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                image_inputs, video_inputs = process_vision_info(messages)
                inputs = self.processor(text=[text], images=image_inputs, videos=video_inputs,
                                        padding=True, return_tensors='pt').to('cuda')
                started = time.time()
                with self.torch.inference_mode():
                    generated = self.model.generate(**inputs, **self.generation)
                tail = generated[0, inputs.input_ids.shape[1]:]
                reply = self.processor.batch_decode([tail], skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
                saved = {**expected, 'reply': reply, 'input_tokens': int(inputs.input_ids.shape[1]),
                         'output_tokens': int(tail.numel()), 'last_token': int(tail[-1]) if tail.numel() else None,
                         'processor_image_grid_thw': inputs.image_grid_thw.cpu().tolist(),
                         'generation_seconds': time.time() - started, 'completed_at': time.time()}
                write(completed, saved)
            parsed = parse_scores(saved['reply'], self.parser)
            calls.append({'kind': kind, 'file_sha256': sha(completed), 'parsed': parsed is not None})
            if parsed is not None:
                values[kind] = parsed['score']
        valid = set(values) == {'SC', 'PQ'}
        result = {**binding, 'label': label, 'status': 'computed' if valid else 'judge_parse_pending',
                  'criterion_scores': values, 'completed_replies': calls}
        if valid:
            sc, pq = min(values['SC']), min(values['PQ'])
            result.update(SC=sc, PQ=pq, overall=math.sqrt(sc * pq))
        write(self.out / (label + '.json'), result)
        print(json.dumps({'case': label, 'status': result['status'], 'SC': result.get('SC'), 'PQ': result.get('PQ')}), flush=True)
        return result
