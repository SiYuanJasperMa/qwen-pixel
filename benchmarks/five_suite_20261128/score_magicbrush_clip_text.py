"""Official local-caption CLIP-T using existing image features and frozen text."""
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


def main():
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True)
    p.add_argument('--image-scores',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--models',nargs='+',default=['Qwen-Image-2.1','GPT-6.1-Sol']);p.add_argument('--once',action='store_true')
    args=p.parse_args();base=args.project/'benchmarks/five_suite_20261128';text_assets=base/'training_assets/magicbrush_clip_text_v1'
    verified=read(text_assets/'validation.json')
    if verified.get('status')!='passed':raise ValueError('Official caption/tokenizer validation not passed')
    if sha(text_assets/'captions.jsonl')!=verified['captions_sha256']:raise ValueError('Frozen captions changed')
    image_identity=read(args.image_scores/'identity.json')
    if image_identity.get('protocol')!='magicbrush_original_clip_i_dino_v1':raise ValueError('Image feature protocol differs')
    os.environ['QWEN_PIXEL_RUNTIME_ROOT']=str(base)
    from runtime_bootstrap import configure
    configure();sys.path.insert(0,str(BASE.parents[1]))
    import numpy as np
    import torch
    from scripts.collect_formal_progress import generation_root,MODELS
    from validate_metric_references import clip_state
    from metric_vendor.openai_clip_model import build_model
    if any(m not in MODELS for m in args.models):raise ValueError('Unknown editing model name')
    torch.set_num_threads(1)
    manifest=read(base/'training_assets/metric_models/verified_manifest.json')
    clip=next(m for m in manifest['models']if m['repo']=='openai/clip-vit-base-patch32');folder=Path(clip['folder'])
    weights=folder/'pytorch_model.bin';expected=next(f['sha256']for f in clip['files']if f['file']=='pytorch_model.bin')
    if sha(weights)!=expected:raise ValueError('CLIP weights changed')
    captions=[json.loads(line)for line in(text_assets/'captions.jsonl').read_text().splitlines()]
    tasks_file=base/'inputs/magicbrush_test/tasks.jsonl';tasks=[json.loads(x)for x in tasks_file.read_text().splitlines()]
    if sha(tasks_file)!=verified['tasks_sha256']or len(captions)!=1053:raise ValueError('Incomplete caption/task binding')
    by_id={c['case_id']:c for c in captions}
    identity={'protocol':'magicbrush_original_local_caption_clip_t_v1','benchmark':'MagicBrush','scheduled':1053,
        'tasks_sha256':sha(tasks_file),'text_validation_sha256':sha(text_assets/'validation.json'),
        'image_identity_sha256':sha(args.image_scores/'identity.json'),'clip_model_revision':clip['revision'],
        'script_sha256':sha(Path(__file__)),'empty_caption_count':len(verified['empty_original_caption_cases']),
        'caption_policy':'official local descriptions unchanged; empty strings retained as BOS/EOS',
        'metric_definition':'cosine of original CLIP image/text projections; oracle uses frozen target image',
        'device':'CPU text encoder; precomputed float32 image features from verified original implementation'}
    old=read(args.out/'identity.json')
    if old and old!=identity:raise ValueError('Preserve old namespace when metric identity changes')
    write(args.out/'identity.json',identity)
    cache=args.out/'text_features.npy'
    if cache.exists():text_features=np.load(cache,allow_pickle=False)
    else:
        state=torch.load(weights,map_location='cpu',weights_only=True,mmap=True)
        model=build_model(clip_state(state,read(folder/'config.json'))).float().eval();del state
        vectors=[]
        with torch.inference_mode():
            for offset in range(0,len(captions),64):
                rows=captions[offset:offset+64];ids=torch.zeros(len(rows),77,dtype=torch.long)
                for i,row in enumerate(rows):ids[i,:len(row['token_ids'])]=torch.tensor(row['token_ids'])
                vectors.append(model.encode_text(ids).float().numpy())
        text_features=np.concatenate(vectors);tmp=cache.with_suffix('.tmp')
        with tmp.open('wb')as stream:np.save(stream,text_features,allow_pickle=False)
        tmp.replace(cache);del model
    if text_features.shape!=(1053,512)or not np.isfinite(text_features).all():raise ValueError('Invalid text feature cache')
    text_by_id={c['case_id']:text_features[i]for i,c in enumerate(captions)}
    print(json.dumps({'CLIP_T_READY':identity}),flush=True)

    def image_feature(path):
        digest=sha(path);key=hashlib.sha256((image_identity['protocol']+image_identity['validation_sha256']+'clip_i'+digest).encode()).hexdigest()
        cache=args.image_scores/'features/clip_i'/(key+'.npy')
        if not cache.is_file():return None,digest
        feature=np.load(cache,allow_pickle=False)
        if feature.shape!=(512,)or not np.isfinite(feature).all():raise ValueError('Invalid image feature cache')
        return feature,digest

    def cosine(a,b):
        denominator=float(np.linalg.norm(a)*np.linalg.norm(b))
        if not denominator>0:raise ValueError('Zero-norm CLIP feature')
        value=float(np.dot(a,b)/denominator)
        if not np.isfinite(value):raise ValueError('Nonfinite CLIP-T')
        return max(-1.,min(1.,value))

    while True:
        for model_name in args.models:
            for task in tasks:
                path=args.out/model_name/(task['id']+'.json')
                if read(path).get('status')=='computed':continue
                g=read(generation_root(base,'magicbrush',model_name)/task['id']/'result.json')
                if not g:continue
                caption=by_id[task['id']]
                row={'case_id':task['id'],'model':model_name,'source_group':task['source_group'],
                     'source_sha256':task['source_sha256'],'reference_sha256':task['reference_sha256'],
                     'empty_original_caption':caption['empty_original_caption'],'updated':time.time()}
                try:
                    if g.get('source_sha256')!=task['source_sha256']or g.get('instruction')!=task['instruction']:raise ValueError('Generation input mismatch')
                    output=g.get('image')or(g.get('execution')or{}).get('output')
                    if not output or not Path(output).is_file():row['status']='output_unavailable'
                    else:
                        target=Path(task['reference_image'])
                        if sha(target)!=task['reference_sha256']:raise ValueError('Frozen target changed')
                        a,digest=image_feature(Path(output));b,_=image_feature(target)
                        if a is None or b is None:row['status']='image_features_pending'
                        else:row.update(status='computed',clip_t=cosine(a,text_by_id[task['id']]),oracle_clip_t=cosine(b,text_by_id[task['id']]),output_sha256=digest)
                except Exception as exc:row.update(status='metric_pending',error_type=type(exc).__name__,error=str(exc)[:300])
                write(path,row)
        summary={'updated':time.time(),**identity,'models':{}}
        for model_name in args.models:
            rows=[read(p)for p in(args.out/model_name).glob('*.json')];valid=[r for r in rows if r.get('status')=='computed']
            summary['models'][model_name]={'scheduled':1053,'recorded':len(rows),'computed':len(valid),
                'output_unavailable':sum(r.get('status')=='output_unavailable'for r in rows),
                'image_features_pending':sum(r.get('status')=='image_features_pending'for r in rows),
                'metric_pending':sum(r.get('status')=='metric_pending'for r in rows),'metric_unrecorded':1053-len(rows),
                'mean_clip_t':sum(r['clip_t']for r in valid)/len(valid)if valid else None,
                'mean_oracle_clip_t_on_same_cases':sum(r['oracle_clip_t']for r in valid)/len(valid)if valid else None,
                'empty_caption_cases_computed':sum(r['empty_original_caption']for r in valid),
                'all_outputs_computed':len(valid)==1053}
        write(args.out/'summary.json',summary);print(json.dumps(summary),flush=True)
        if args.once:break
        time.sleep(600)


if __name__=='__main__':main()
