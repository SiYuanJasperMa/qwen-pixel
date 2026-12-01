"""Source-only single-call API smoke. No transport/request archives."""
import os
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
import sys
sys.dont_write_bytecode = True
import ast
import base64
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import requests
from PIL import Image

PROJECT = Path('/mnt/bn/embodied-lf3/masiyuan/qwen_pixel')
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / 'scripts'))
sys.path.insert(0, '/mnt/bn/embodied-lf3/masiyuan/traex_api_proxy')
import responses_proxy as bridge
from build_teacher_magicbrush_inpaint import run_code
from pixel.teacher_api import make_client, judge_edit

MODELS = ['GPT-6.1-Sol', 'GPT-6.2-Sol', 'DeepSeek-V4.1-Flash', 'GLM-5.4']
SYSTEM = 'You edit a source RGB image by returning one complete JSON response with an executable Python program. Use only the provided source and instruction.'
PROMPT = """Edit the provided image according to this instruction:
{instruction}

Return one JSON object with visual_evidence, target_object, target_region,
editing_intent, editing_plan, preservation_constraints, executable_code, and
requires_inpaint. executable_code must define def edit(image), returning a PIL
RGB image. Use image.size and source-relative coordinates. Preserve content
that is not requested to change.
Available libraries: PIL, NumPy as np, classical OpenCV as cv2, math and random.
You may import these libraries in your code. Classical masks, filters, drawing,
patch copying and inpainting are allowed. Do not read external images or
targets, use network/shell, call learned image generators or segmenters, or
embed an output bitmap. Return the complete answer in this single response.
"""

def parse_answer(text):
    decoder = json.JSONDecoder()
    for i, char in enumerate(text):
        if char == '{':
            try:
                obj, _ = decoder.raw_decode(text[i:])
                if isinstance(obj, dict) and isinstance(obj.get('executable_code'), str):
                    return obj
            except ValueError:
                pass
    raise ValueError('No complete editing JSON object')

def audit(code):
    tree = ast.parse(code)
    imports = {'PIL', 'numpy', 'cv2', 'math', 'random', 'colorsys', 'statistics',
               'itertools', 'functools', 'collections', 're'}
    forbidden = {'open', 'eval', 'exec', 'compile', '__import__', 'system',
                 'popen', 'save', 'imread', 'imwrite', 'fromfile',
                 'tofile', 'memmap', 'loadtxt', 'savetxt', 'VideoCapture',
                 'globals', 'locals', 'getattr', 'setattr', 'vars', 'dir',
                 'getenv', 'read_text', 'read_bytes', 'write_text', 'write_bytes',
                 'FileStorage', 'CascadeClassifier', 'input', 'breakpoint'}
    for n in ast.walk(tree):
        if isinstance(n, ast.Import) and any(a.name.split('.')[0] not in imports for a in n.names):
            raise ValueError('Import outside declared pixel runtime')
        if isinstance(n, ast.ImportFrom) and (n.module or '').split('.')[0] not in imports:
            raise ValueError('Import outside declared pixel runtime')
        if isinstance(n, ast.Attribute) and n.attr.startswith('__'):
            raise ValueError('Introspection outside execution contract')
        if isinstance(n, ast.Attribute) and n.attr in {'os', 'sys', 'environ'}:
            raise ValueError('Environment dependency outside execution contract')
        if isinstance(n, ast.Attribute) and n.attr in {'dnn', 'ml'}:
            raise ValueError('Learned OpenCV backend outside execution contract')
        if isinstance(n, ast.Name) and n.id == '__builtins__':
            raise ValueError('Builtin introspection outside execution contract')
        if isinstance(n, ast.Call):
            name = n.func.id if isinstance(n.func, ast.Name) else n.func.attr if isinstance(n.func, ast.Attribute) else ''
            if name == 'load':
                owner = n.func.value if isinstance(n.func, ast.Attribute) else None
                while isinstance(owner, ast.Attribute): owner = owner.value
                if not isinstance(n.func, ast.Attribute) or (isinstance(owner, ast.Name) and owner.id in {'np','numpy','cv2'}):
                    raise ValueError('External file loader outside execution contract')
            if name in forbidden:
                raise ValueError('File/side-effect dependency outside execution contract')
    if len(code) > 60000:
        raise ValueError('Program exceeds declared payload budget')

def native_call(model, source, instruction, reference=None, *, max_output_tokens=8192,
                image_first=False, system_message=None, prompt_template=None, extra_images=None,
                reasoning_effort='high'):
    auth_path = Path(os.environ.get('QWEN_PIXEL_API_AUTH_PATH',
                                   str(Path.home() / '.trae/cli/auth.json')))
    credential = json.loads(auth_path.read_text())['trae']
    token = credential['access_token']
    if credential.get('credential_kind') != 'cloud_cli_jwt':
        raise RuntimeError('Configured raw-chat authentication kind is not supported')
    headers = {'Authorization': 'Cloud-CLI-JWT ' + token, 'Content-Type': 'application/json',
        'Accept': 'text/event-stream', 'x-app-id': '6eefa01c-1036-4c7e-9ca5-d891f63bfcd8',
        'x-ide-function': 'traecli_next', 'x-ide-version-code': '20261108',
        'version': '0.214.1', 'x-agent-flag': '1', 'originator': 'codex_exec',
        'User-Agent': 'codex_exec/0.167.0'}
    request = {'model': 'traex/' + model, 'max_output_tokens': max_output_tokens,
        'reasoning': {'effort': reasoning_effort}, 'input': [
            {'role': 'system', 'content': [{'type': 'input_text', 'text': SYSTEM if system_message is None else system_message}]},
            {'role': 'user', 'content': [
                {'type': 'input_text', 'text': (PROMPT if prompt_template is None else prompt_template).format(instruction=instruction)},
                {'type': 'input_image', 'image_url': 'data:image/png;base64,' + base64.b64encode(source.read_bytes()).decode()}]}]}
    if image_first:
        request['input'][1]['content'].reverse()
    for label, path in extra_images or []:
        request['input'][1]['content'].extend([
            {'type': 'input_text', 'text': label},
            {'type': 'input_image', 'image_url': 'data:image/png;base64,' + base64.b64encode(Path(path).read_bytes()).decode()},
        ])
    if reference is not None:
        request['input'][1]['content'].extend([
            {'type': 'input_text', 'text': 'The following image is a desired reference available only for constructing training supervision. The first image remains the source. The student and edit(image) runtime receive no reference. Use it to understand the desired edit, and keep the visible plan grounded in the source and instruction. Do not encode or reconstruct a target bitmap.'},
            {'type': 'input_image', 'image_url': 'data:image/png;base64,' + base64.b64encode(reference.read_bytes()).decode()},
        ])
    payload = bridge.native_request(request)
    chunks, usage, finish, metadata = [], {}, None, {}
    session = requests.Session()
    session.trust_env = False
    started = time.monotonic()
    with session.post('https://copilot-cn.bytedance.net/api/ide/v2/llm_raw_chat',
                      headers=headers, json=payload, stream=True, timeout=(15, 1200)) as response:
        if response.status_code != 200:
            raise RuntimeError('Raw-chat HTTP status ' + str(response.status_code))
        for event, data in bridge.sse_events(response):
            try:
                value = json.loads(data)
            except ValueError:
                continue
            if event == 'output' and isinstance(value, dict) and value.get('response'):
                chunks.append(value['response'])
            elif event == 'token_usage':
                usage = value
            elif event == 'metadata':
                metadata = {k: v for k, v in value.items() if k in ['request_id', 'model_name', 'model_version', 'response_id']}
            elif event == 'done':
                finish = value.get('finish_reason') if isinstance(value, dict) else value
            elif event in ('error', 'exception'):
                raise RuntimeError(('Raw-chat error ' + json.dumps(value))[:800].replace(token, '[redacted]'))
    if finish is None:
        raise RuntimeError('Stream ended without terminal event')
    status, _ = bridge.terminal_status(finish)
    if status != 'completed':
        raise RuntimeError('Incomplete model output: ' + str(finish))
    text = ''.join(chunks)
    return text, {'native_model': payload['model_name'], 'native_max_tokens': payload['max_tokens'],
        'caller_max_output_tokens': max_output_tokens, 'reasoning_effort': reasoning_effort, 'finish_reason': finish,
        'usage': usage, 'metadata': metadata, 'elapsed_seconds': time.monotonic() - started}

def one(model, task):
    folder = ROOT / 'api_smoke' / model
    folder.mkdir(parents=True, exist_ok=True)
    record = {'model': model, 'case_id': task['id'], 'scope': 'smoke_only_not_benchmark_score',
        'protocol': 'source_only_single_completion_v1', 'status': 'pending'}
    start = time.time()
    try:
        text, info = native_call(model, Path(task['image']), task['instruction'])
        record.update(info, visible_answer_sha256=hashlib.sha256(text.encode()).hexdigest())
        answer = parse_answer(text)
        (folder / 'answer.json').write_text(json.dumps(answer, ensure_ascii=False, indent=2))
        code = answer['executable_code']
        audit(code)
        (folder / 'program.py').write_text(code)
        execution = run_code(code, Path(task['image']), folder / 'edited.png')
        record['execution'] = execution
        record['status'] = 'executed' if execution['status'] == 'passed' else 'execution_failed'
        if execution['status'] == 'passed':
            try:
                judge = judge_edit(make_client(), task['image'], execution['output'],
                                   task['instruction'], strict_extent=True)
                record['judge'] = judge
                strict = all(judge.get(k, 0) >= 4 for k in ['instruction_adherence', 'preservation', 'visual_quality', 'target_extent_score']) and judge.get('target_extent_complete') is True
                record['strict_image_pass'] = strict
                record['status'] = 'image_pass' if strict else 'image_fail'
            except Exception as exc:
                record['status'] = 'judge_pending'
                record['judge_error_type'] = type(exc).__name__
    except Exception as exc:
        record['status'] = 'probe_error'
        record['error'] = str(exc)[:1000]
    record['wall_seconds'] = time.time() - start
    (folder / 'result.json').write_text(json.dumps(record, ensure_ascii=False, indent=2))
    print(json.dumps({'model': model, 'status': record['status'], 'seconds': round(record['wall_seconds'], 1),
                      'error': record.get('error'), 'tokens': record.get('usage')}), flush=True)
    return record

def main():
    task = json.loads((PROJECT / 'data/magicbrush_dev32_v1/tasks.jsonl').read_text().splitlines()[0])
    source = ROOT / 'smoke_source.png'
    Image.open(task['image']).convert('RGB').save(source)
    task['image'] = str(source)
    (ROOT / 'smoke_task.json').write_text(json.dumps(task, ensure_ascii=False, indent=2))
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = [f.result() for f in as_completed([pool.submit(one, model, task) for model in MODELS])]
    (ROOT / 'api_smoke_summary.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
