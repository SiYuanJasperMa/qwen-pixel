import json
from pathlib import Path
import pytest

from benchmark_radar.qwen_http import QwenCall
from benchmark_radar.agentic_core import candidate_identity


class Response:
    def __init__(self, value):
        self.value = value

    def raise_for_status(self):
        pass

    def json(self):
        return self.value


def test_local_qwen_call_preserves_two_images_budget_and_exact_tokens(tmp_path):
    from PIL import Image
    source, output = tmp_path / 'source.png', tmp_path / 'output.png'
    Image.new('RGB', (4, 4), 'blue').save(source)
    Image.new('RGB', (4, 4), 'red').save(output)
    seen = {}
    class Session:
        def post(self, url, json, timeout):
            seen['body'] = json
            return Response({'model': 'qwen_sft', 'id': 'r1', 'prompt_token_ids': [1, 2, 3],
                'usage': {'prompt_tokens': 3, 'completion_tokens': 2, 'total_tokens': 5},
                'choices': [{'token_ids': [4, 5], 'finish_reason': 'stop',
                             'message': {'content': '{"decision":"finish"}'}}]})
    plan = {'baseline_model': 'Qwen4-LoRA-r128-step4500', 'served_name': 'qwen_sft',
            'server_url': 'http://127.0.0.1:19184/v1', 'root': str(tmp_path)}
    call = QwenCall(plan, Session)
    text, metadata = call(plan['baseline_model'], source, 'edit', system_message='source only',
                          prompt_template='Review {instruction}', extra_images=[('Current artifact', output)])
    assert text == '{"decision":"finish"}'
    assert metadata['native_model'] == 'qwen_sft' and metadata['input_tokens'] == 3
    assert seen['body']['temperature'] == 0 and seen['body']['seed'] == 42
    assert seen['body']['max_completion_tokens'] == 8192 and seen['body']['return_token_ids']
    content = seen['body']['messages'][1]['content']
    assert sum(part['type'] == 'image_url' for part in content) == 2
    assert seen['body']['chat_template_kwargs'] == {'reasoning_effort': 'off', 'preserve_thinking': True}
    trace = json.loads(Path(metadata['raw_response_path']).read_text())
    assert trace['identity']['extra_image_labels'] == ['Current artifact']
    with pytest.raises(ValueError, match='never replayed'):
        call(plan['baseline_model'], source, 'edit', system_message='source only',
             prompt_template='Review {instruction}', extra_images=[('Current artifact', output)])


def test_qwen_baseline_identity_is_model_specific():
    row = {'id': 'x', 'instruction': 'edit', 'source_sha256': 's', 'model': 'Qwen4-35B-A3B'}
    candidate_identity(row, row, {**row, 'status': 'judged'}, expected_model='Qwen4-35B-A3B')
    with pytest.raises(ValueError):
        candidate_identity(row, row, {**row, 'status': 'judged'}, expected_model='Qwen4-LoRA-r128-step4500')


def test_radar_keeps_agentic_checkpoint_and_its_single_call_control(tmp_path):
    from benchmark_radar.sft_radar import draw
    names = ['Qwen4-LoRA-r128-step4500', 'Qwen4-LoRA-r128-step5030',
             'Qwen4-LoRA-r128-step4500-Agentic-3call']
    summary = {'models': names, 'benchmarks': ['MagicBrush'],
               'extra_models': [{'name': n, 'label': n,
                                 'inference_mode': 'agentic' if n.endswith('Agentic-3call') else 'single-call'}
                                for n in names],
               'cells': {'MagicBrush': {n: {'complete': True, 'strict_success_rate': .1} for n in names}}}
    assert draw(summary, {'root': str(tmp_path)}, tmp_path / 'site') == names
