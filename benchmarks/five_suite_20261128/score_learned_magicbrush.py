"""Original CLIP-I/DINO scoring of saved MagicBrush images, after equivalence checks."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

BASE=Path(__file__).resolve().parent
sys.dont_write_bytecode=True


def read(path):
    try:return json.loads(path.read_text())
    except(FileNotFoundError,json.JSONDecodeError):return {}


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def preprocess(image,kind):
    import numpy as np
    import torch
    from PIL import Image
    image=image.convert('RGB');w,h=image.size;n=224 if kind=='clip_i'else 256
    size=(n,int(n*h/w))if w<h else(int(n*w/h),n)
    image=image.resize(size,Image.Resampling.BICUBIC)
    x=int(round((image.width-224)/2));y=int(round((image.height-224)/2))
    image=image.crop((x,y,x+224,y+224))
    tensor=torch.from_numpy(np.array(image)).permute(2,0,1).float().div(255.)
    mean,std=((.48145466,.4578275,.40821073),(.26862954,.26130258,.27577711))if kind=='clip_i'else((.485,.456,.406),(.229,.224,.225))
    return(tensor-torch.tensor(mean)[:,None,None])/torch.tensor(std)[:,None,None]


def main():
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True)
    p.add_argument('--validation',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--models',nargs='+',default=['Qwen-Image-2.1']);p.add_argument('--device',default='cpu')
    p.add_argument('--limit',type=int,default=0);p.add_argument('--once',action='store_true');args=p.parse_args()
    validation=read(args.validation)
    if validation.get('status')!='passed'or len(validation.get('models',{}))!=2:
        raise ValueError('Both official model references must pass before any scoring')
    base=args.project/'benchmarks/five_suite_20261128'
    os.environ['QWEN_PIXEL_RUNTIME_ROOT']=str(base)
    from runtime_bootstrap import configure
    configure();sys.path.insert(0,str(BASE.parents[1]))
    import numpy as np
    import torch
    from PIL import Image
    from scripts.collect_formal_progress import generation_root,MODELS
    from validate_metric_references import clip_state,dino_state
    from metric_vendor.openai_clip_model import build_model
    from metric_vendor.dino_vision_transformer import vit_small
    if any(model not in MODELS for model in args.models):raise ValueError('Unknown formal model')
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    assets=read(base/'training_assets/metric_models/verified_manifest.json')
    sources={r['repo']:r for r in assets['models']};models={}
    for name,kind in [('openai/clip-vit-base-patch32','clip_i'),('facebook/dino-vits16','dino')]:
        item=sources[name];folder=Path(item['folder']);weights=folder/'pytorch_model.bin'
        expected=next(f['sha256']for f in item['files']if f['file']=='pytorch_model.bin')
        if sha(weights)!=expected:raise ValueError('Metric weights changed')
        state=torch.load(weights,map_location='cpu',weights_only=True,mmap=True);config=read(folder/'config.json')
        if kind=='clip_i':model=build_model(clip_state(state,config)).float().eval()
        else:model=vit_small(patch_size=16).float().eval();model.load_state_dict(dino_state(state,config),strict=True)
        models[kind]=model.to(args.device);del state
    tasks_file=base/'inputs/magicbrush_test/tasks.jsonl';tasks=[json.loads(x)for x in tasks_file.read_text().splitlines()]
    if len(tasks)!=1053 or len({t['id']for t in tasks})!=1053:raise ValueError('Incomplete/duplicate official all-turn cases')
    identity={'protocol':'magicbrush_original_clip_i_dino_v1','benchmark':'MagicBrush','scheduled':1053,
              'tasks_sha256':sha(tasks_file),'validation_sha256':sha(args.validation),
              'script_sha256':sha(Path(__file__)),'helper_sha256':sha(BASE/'validate_metric_references.py'),
              'metric_revisions':{k:v['revision']for k,v in sources.items()},
              'setting':'official single-turn all-turn; saved outputs only',
              'metric_definition':'cosine to frozen target using official CLIP ViT-B/32 and DINO ViT-S/16 preprocessing',
              'dtype':'float32; TF32 disabled','device':args.device,'clip_t':'pending official captions/tokenizer validation'}
    old=read(args.out/'identity.json')
    if old and old!=identity:raise ValueError('Preserve existing metric namespace on identity change')
    write(args.out/'identity.json',identity)
    print(json.dumps({'METRIC_MODELS_READY':identity}),flush=True)

    def feature(path,kind):
        digest=sha(path);key=hashlib.sha256((identity['protocol']+identity['validation_sha256']+kind+digest).encode()).hexdigest()
        cache=args.out/'features'/kind/(key+'.npy')
        if cache.exists():value=np.load(cache,allow_pickle=False)
        else:
            with Image.open(path)as image:batch=preprocess(image,kind).unsqueeze(0).to(args.device)
            with torch.inference_mode():result=models[kind].encode_image(batch)if kind=='clip_i'else models[kind](batch)
            value=result.float().cpu().numpy()[0];cache.parent.mkdir(parents=True,exist_ok=True)
            tmp=cache.with_suffix('.tmp')
            with tmp.open('wb')as stream:np.save(stream,value,allow_pickle=False)
            tmp.replace(cache)
        if value.shape!=((512 if kind=='clip_i' else 384),)or not np.isfinite(value).all():raise ValueError('Invalid cached metric feature')
        return value,digest

    while True:
        for model in args.models:
            for task in tasks[:args.limit]if args.limit else tasks:
                destination=args.out/model/(task['id']+'.json')
                if read(destination).get('status')=='computed':continue
                generation=read(generation_root(base,'magicbrush',model)/task['id']/'result.json')
                if not generation:continue
                row={'case_id':task['id'],'model':model,'source_group':task['source_group'],
                     'source_sha256':task['source_sha256'],'reference_sha256':task['reference_sha256'],'updated':time.time()}
                output=generation.get('image')or(generation.get('execution')or{}).get('output')
                try:
                    if generation.get('source_sha256')!=task['source_sha256']or generation.get('instruction')!=task['instruction']:raise ValueError('Generation differs from frozen input')
                    if not output or not Path(output).is_file():row['status']='output_unavailable'
                    else:
                        target=Path(task['reference_image'])
                        if sha(target)!=task['reference_sha256']:raise ValueError('Frozen reference changed')
                        metrics={}
                        for kind in models:
                            a,digest=feature(Path(output),kind);b,_=feature(target,kind)
                            denominator=float(np.linalg.norm(a)*np.linalg.norm(b))
                            if not denominator>0:raise ValueError('Zero-norm metric feature')
                            score=float(np.dot(a,b)/denominator)
                            if not np.isfinite(score):raise ValueError('Nonfinite similarity')
                            metrics[kind]=max(-1.,min(1.,score))
                        row.update(status='computed',metrics=metrics,output_sha256=digest)
                except Exception as exc:row.update(status='metric_pending',error_type=type(exc).__name__,error=str(exc)[:300])
                write(destination,row)
        summary={'updated':time.time(),**identity,'models':{}}
        for model in args.models:
            rows=[read(p)for p in(args.out/model).glob('*.json')];valid=[r for r in rows if r.get('status')=='computed']
            summary['models'][model]={'scheduled':1053,'recorded':len(rows),'computed':len(valid),
                'output_unavailable':sum(r.get('status')=='output_unavailable'for r in rows),
                'metric_pending':sum(r.get('status')=='metric_pending'for r in rows),
                'generation_pending':1053-len(rows),
                'mean_clip_i':sum(r['metrics']['clip_i']for r in valid)/len(valid)if valid else None,
                'mean_dino':sum(r['metrics']['dino']for r in valid)/len(valid)if valid else None,
                'all_outputs_computed':len(valid)==1053}
        write(args.out/'summary.json',summary);print(json.dumps(summary),flush=True)
        if args.once:break
        time.sleep(600)


if __name__=='__main__':main()
