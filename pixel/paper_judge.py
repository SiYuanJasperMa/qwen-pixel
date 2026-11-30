"""Declared common-canvas image judge; keep native outputs and legacy scores intact."""
from __future__ import annotations
import base64
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'benchmarks/five_suite_20261128'
MODEL = 'GPT-6.2-Sol'
VERSION = 'paper_image_outcome_gpt62_source_canvas_v2'
PROMPT = '''Judge an image edit. Image 1 is the source and image 2 is the edited result.
Instruction: {instruction}
Score instruction_adherence, preservation, visual_quality, target_extent_score from 1 to 5.
Evaluate the actual images, including full coverage of the requested visible target.
A no-op, wrong target, partial-target shortcut, or broad spill must fail.
For clothing edits preserve skin; for whole-object edits require the full visible object.
Image 3 is absolute RGB source/result difference amplified by a fixed factor of 4.
It is diagnostic evidence of changes and spill, not evidence of visual quality.
Both evaluation images share the source canvas. Native output dimensions may differ;
when needed the output is resized by Lanczos only for evaluation. Do not reward an
unchanged image for preservation alone; appearance and requested edit must both work.
Return one JSON object only with instruction_adherence, preservation, visual_quality,
target_extent_score, target_extent_complete (boolean), pass (boolean), and a short reason.
'''


def judge(source, edited, instruction, *, model=MODEL):
    sys.path.insert(0, str(BASE))
    from api_probe import native_call
    from pixel.edit_difference import difference_evidence
    source, edited = Path(source), Path(edited)
    with Image.open(source) as im: original = im.convert('RGB')
    with Image.open(edited) as im:
        native_size, native_mode = list(im.size), im.mode
        if im.mode == 'RGBA':
            native = Image.alpha_composite(Image.new('RGBA', im.size, 'white'), im).convert('RGB')
        else: native = im.convert('RGB')
    aligned = native.resize(original.size, Image.Resampling.LANCZOS) if native.size != original.size else native
    folder = BASE / 'runtime/paper_judge_tmp'; folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as temporary:
        temp = Path(temporary)
        src, result, diff = temp/'source.png', temp/'result.png', temp/'difference.png'
        original.save(src); aligned.save(result)
        stats, block = difference_evidence(src, result)
        diff.write_bytes(base64.b64decode(block['image_url']['url'].split(',', 1)[1]))
        text, metadata = native_call(model, src, instruction, max_output_tokens=2048,
            image_first=True, system_message='You evaluate actual image-edit outcomes fairly. Return JSON scores only.',
            prompt_template=PROMPT, extra_images=[('Image 2: edited result.', result),
                                                ('Image 3: fixed 4x absolute RGB difference.', diff)])
    decoder = json.JSONDecoder(); judgment = None
    for i, char in enumerate(text):
        if char == '{':
            try:
                value, _ = decoder.raw_decode(text[i:])
                if isinstance(value, dict) and 'instruction_adherence' in value:
                    judgment = value; break
            except ValueError: pass
    if judgment is None: raise ValueError('Judge did not return complete scores')
    fields = ['instruction_adherence','preservation','visual_quality','target_extent_score']
    if any(type(judgment.get(k)) not in (int, float) or not 1 <= judgment[k] <= 5 for k in fields):
        raise ValueError('Invalid image judge grade')
    if type(judgment.get('target_extent_complete')) is not bool:
        raise ValueError('Missing extent completeness verdict')
    strict = all(judgment[k] >= 4 for k in fields) and judgment['target_extent_complete'] is True
    return {'judge': judgment, 'mean_score': sum(judgment[k] for k in fields)/4,
            'image_pass': strict, 'judge_protocol': VERSION if model==MODEL else 'paper_image_outcome_'+model.lower().replace('.','').replace('-','')+'_source_canvas_v2', 'judge_model': model,
            'call_metadata': metadata, 'difference_evidence': stats,
            'alignment': {'source_size': list(original.size), 'native_output_size': native_size,
                          'native_output_mode': native_mode, 'output_resized': native_size != list(original.size),
                          'evaluation_canvas': 'source RGB dimensions', 'resampling': 'Lanczos when needed'},
            'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
            'output_sha256': hashlib.sha256(edited.read_bytes()).hexdigest()}
