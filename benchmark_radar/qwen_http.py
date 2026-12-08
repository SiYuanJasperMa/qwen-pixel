"""Local greedy vLLM adapter for the shared execution/visual refinement harness."""
import base64
import hashlib
import json
from pathlib import Path
import time

import requests


class QwenCall:
    def __init__(self, plan, session_factory=requests.Session):
        self.plan = plan
        self.session_factory = session_factory

    def __call__(self, model, source, instruction, *, max_output_tokens=8192,
                 reasoning_effort='high', system_message=None, prompt_template=None, extra_images=None):
        source = Path(source)
        if model != self.plan['baseline_model'] or max_output_tokens != 8192:
            raise ValueError('Actor and output budget must match the frozen Qwen protocol')
        text = prompt_template.format(instruction=instruction)
        content = [{'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' +
                    base64.b64encode(source.read_bytes()).decode()}}, {'type': 'text', 'text': text}]
        image_paths = [source]
        for label, image in extra_images or []:
            image = Path(image)
            content += [{'type': 'text', 'text': label}, {'type': 'image_url', 'image_url': {
                'url': 'data:image/png;base64,' + base64.b64encode(image.read_bytes()).decode()}}]
            image_paths.append(image)
        if len(image_paths) > 2:
            raise ValueError('Source and current artifact are the only images allowed')
        body = {'model': self.plan['served_name'], 'messages': [
            {'role': 'system', 'content': system_message}, {'role': 'user', 'content': content}],
            'max_completion_tokens': 8192, 'temperature': 0, 'top_p': 1, 'top_k': -1,
            'repetition_penalty': 1, 'seed': 42, 'n': 1, 'stream': False, 'tools': [],
            'return_token_ids': True, 'return_prompt_text': True, 'skip_special_tokens': False,
            'chat_template_kwargs': {'reasoning_effort': 'off', 'preserve_thinking': True}}
        identity = {'model': model, 'served_name': self.plan['served_name'], 'system': system_message,
                    'text': text, 'image_paths': [str(p) for p in image_paths],
                    'extra_image_labels': [label for label, image in extra_images or []],
                    'image_sha256': [hashlib.sha256(p.read_bytes()).hexdigest() for p in image_paths],
                    'temperature': 0, 'seed': 42, 'max_completion_tokens': 8192,
                    'chat_template_kwargs': body['chat_template_kwargs']}
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        folder = Path(self.plan['root']) / 'runtime/http_traces'
        folder.mkdir(parents=True, exist_ok=True)
        trace = folder / (key + '.json')
        if trace.exists():
            raise ValueError('A completed Qwen request is never replayed')
        started = time.monotonic()
        session = self.session_factory()
        session.trust_env = False
        response = session.post(self.plan['server_url'] + '/chat/completions', json=body, timeout=(10, 1200))
        response.raise_for_status()
        value = response.json()
        # Persist the completed response before validating it; an incompatible
        # response is evidence and must never cause an unnoticed second call.
        trace.write_text(json.dumps({'identity': identity, 'response': value}, ensure_ascii=False, indent=2) + '\n')
        if value.get('model') != self.plan['served_name'] or len(value.get('choices', [])) != 1:
            raise ValueError('Returned Qwen model or completion count differs')
        choice = value['choices'][0]
        prompt_ids, output_ids = value.get('prompt_token_ids'), choice.get('token_ids')
        if (not isinstance(prompt_ids, list) or not all(type(x) is int for x in prompt_ids)
                or not isinstance(output_ids, list) or not all(type(x) is int for x in output_ids)):
            raise ValueError('Exact native prompt and output token IDs are required')
        if len(prompt_ids) + 8192 > 16384:
            raise ValueError('Actual Qwen native context exceeds the frozen budget')
        finish = choice.get('finish_reason')
        if finish not in ('stop', 'length'):
            raise ValueError('Unsupported Qwen terminal reason: ' + str(finish))
        answer = choice.get('message', {}).get('content')
        if not isinstance(answer, str):
            raise ValueError('A visible Qwen response is required')
        info = {'native_model': self.plan['served_name'], 'native_max_tokens': 8192,
                'caller_max_output_tokens': 8192, 'reasoning_effort': 'off', 'finish_reason': finish,
                'usage': value.get('usage'), 'metadata': {'request_id': value.get('id'),
                'system_fingerprint': value.get('system_fingerprint')}, 'backend': 'vllm_local_api',
                'input_tokens': len(prompt_ids), 'output_tokens': len(output_ids),
                'prompt_token_ids_sha256': hashlib.sha256(json.dumps(prompt_ids).encode()).hexdigest(),
                'raw_response_path': str(trace), 'elapsed_seconds': time.monotonic() - started}
        return answer, info
