"""Persist actual outcome-judge replies so infrastructure failures do not lose SFT targets."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
from PIL import Image
from .paper_judge_v3 import PROMPT
from .reward import score_judgment


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.' + str(os.getpid()) + '.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def cached_judge(directory, source, edited, instruction, model='GPT-5.6-Sol'):
    from api_probe import native_call
    directory, source, edited = Path(directory), Path(source), Path(edited)
    identity = {'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'output_sha256': hashlib.sha256(edited.read_bytes()).hexdigest(),
        'instruction': instruction, 'model': model, 'protocol': 'paper_gpt56sol_two_image_low_v3',
        'prompt_sha256': hashlib.sha256(PROMPT.encode()).hexdigest()}
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    folder = directory / key
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'reply.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        reply_path = folder / 'completed_reply.json'
        attempt_path = folder / 'attempt.json'
        reply = json.loads(reply_path.read_text()) if reply_path.exists() else None
        if reply is None:
            previous = json.loads(attempt_path.read_text()) if attempt_path.exists() else {}
            if previous and (previous.get('status') != 'confirmed_rate_rejection'
                             or previous.get('attempts', 0) >= 3
                             or time.time() - previous.get('updated', 0) < 60):
                raise RuntimeError('Judge pending; preserve the SFT target and do not blindly reissue')
            attempts = previous.get('attempts', 0) + 1
            with Image.open(source) as image:
                original = image.convert('RGB')
            with Image.open(edited) as image:
                result = Image.alpha_composite(Image.new('RGBA', image.size, 'white'), image).convert('RGB') if image.mode == 'RGBA' else image.convert('RGB')
            if result.size != original.size:
                result = result.resize(original.size, Image.Resampling.LANCZOS)
            with (directory / 'judge_request_serial.lock').open('a') as serial:
                fcntl.flock(serial, fcntl.LOCK_EX)
                write(attempt_path, {**identity, 'status': 'request_started', 'attempts': attempts, 'updated': time.time()})
                try:
                    temp_root = directory / 'tmp'
                    temp_root.mkdir(exist_ok=True)
                    with tempfile.TemporaryDirectory(dir=temp_root) as temporary:
                        src, out = Path(temporary) / 'source.png', Path(temporary) / 'result.png'
                        original.save(src)
                        result.save(out)
                        raw, metadata = native_call(model, src, instruction, max_output_tokens=2048,
                            image_first=True, reasoning_effort='low',
                            system_message='You are an impartial image-edit quality evaluator. Return JSON scores only.',
                            prompt_template=PROMPT, extra_images=[('Image 2 is the edited result.', out)])
                    reply = {**identity, 'key': key, 'raw': raw, 'metadata': metadata}
                    write(reply_path, reply)
                    write(attempt_path, {**identity, 'status': 'completed_reply_saved', 'attempts': attempts, 'updated': time.time()})
                except Exception as error:
                    write(attempt_path, {**identity, 'status': 'confirmed_rate_rejection' if '4055' in str(error) else 'transport_unverified',
                        'attempts': attempts, 'updated': time.time(), 'error': str(error)[:800]})
                    raise
        if any(reply.get(k) != v for k, v in identity.items()):
            raise ValueError('Cached completed judge reply belongs to another input')
        decoder = json.JSONDecoder()
        scores = None
        for i, char in enumerate(reply['raw']):
            if char == '{':
                try:
                    value, _ = decoder.raw_decode(reply['raw'][i:])
                    if isinstance(value, dict) and 'instruction_adherence' in value:
                        scores = value
                        break
                except ValueError:
                    pass
        fields = ['instruction_adherence', 'preservation', 'visual_quality', 'target_extent_score']
        if scores is None or any(type(scores.get(k)) not in (int, float) or not 1 <= scores[k] <= 5 for k in fields):
            raise ValueError('Completed judge reply is unparsed; preserve it and never reissue')
        if type(scores.get('target_extent_complete')) is not bool:
            raise ValueError('Completed judge reply has no extent verdict; never reissue')
        scores = {**scores, 'pass': scores['target_extent_complete'] and all(scores[k] >= 4 for k in fields),
                  'rubric_version': 'full_visible_target_v1'}
        result = score_judgment(scores)
        result.update(judge_model=model, judge_protocol=identity['protocol'], completed_reply_path=str(reply_path))
        return result
