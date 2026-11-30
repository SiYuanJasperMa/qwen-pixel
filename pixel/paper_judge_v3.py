"""Two-image common-canvas judge, with explicitly fixed low reasoning budget."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'benchmarks/five_suite_20261128'
PROMPT='''Evaluate the actual edit in Image 2 against Image 1, the source.
Instruction: {instruction}
Score instruction_adherence, preservation of unrelated content, visual_quality,
and target_extent_score from 1 to 5. Require the entire requested visible target.
No-op, wrong target, partial-object edits, and broad spill must fail. Do not reward
preservation alone when the requested edit is missing. Judge the images, not claims.
Output may have been resized to the source canvas by Lanczos for evaluation;
assess the visible quality, alignment, and preservation on that shared canvas.
Return one JSON object only: instruction_adherence, preservation, visual_quality,
target_extent_score, target_extent_complete (boolean), pass (boolean), reason.
'''


def judge(source,edited,instruction,*,model='GPT-5.6-Sol'):
    sys.path.insert(0,str(BASE))
    from api_probe import native_call
    source,edited=Path(source),Path(edited)
    with Image.open(source)as im:original=im.convert('RGB')
    with Image.open(edited)as im:
        size,mode=list(im.size),im.mode
        result=Image.alpha_composite(Image.new('RGBA',im.size,'white'),im).convert('RGB')if im.mode=='RGBA'else im.convert('RGB')
    if result.size!=original.size:result=result.resize(original.size,Image.Resampling.LANCZOS)
    directory=BASE/'runtime/paper_judge_tmp';directory.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory)as temp:
        src,out=Path(temp)/'source.png',Path(temp)/'result.png';original.save(src);result.save(out)
        raw,metadata=native_call(model,src,instruction,max_output_tokens=2048,image_first=True,
            reasoning_effort='low',system_message='You are an impartial image-edit quality evaluator. Return JSON scores only.',
            prompt_template=PROMPT,extra_images=[('Image 2 is the edited result.',out)])
    decoder=json.JSONDecoder();scores=None
    for i,char in enumerate(raw):
        if char=='{':
            try:
                value,_=decoder.raw_decode(raw[i:])
                if isinstance(value,dict)and'instruction_adherence'in value:scores=value;break
            except ValueError:pass
    keys=['instruction_adherence','preservation','visual_quality','target_extent_score']
    if scores is None or any(type(scores.get(k))not in(int,float)or not 1<=scores[k]<=5 for k in keys):raise ValueError('Invalid judge grades')
    if type(scores.get('target_extent_complete'))is not bool:raise ValueError('Missing extent verdict')
    return {'judge':scores,'judge_model':model,'judge_protocol':'paper_'+model.lower().replace('.','').replace('-','')+'_two_image_low_v3',
        'mean_score':sum(scores[k]for k in keys)/4,'image_pass':scores['target_extent_complete']and all(scores[k]>=4 for k in keys),
        'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'output_sha256':hashlib.sha256(edited.read_bytes()).hexdigest(),
        'call_metadata':metadata,'prompt_sha256':hashlib.sha256(PROMPT.encode()).hexdigest(),
        'alignment':{'source_size':list(original.size),'native_output_size':size,'native_output_mode':mode,
                     'output_resized':size!=list(original.size),'evaluation_canvas':'source RGB dimensions','resampling':'Lanczos when needed'}}
