"""Freeze official CLIP-T captions and verify the original tokenizer vocabulary."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import time

BASE=Path(__file__).resolve().parent


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True);args=p.parse_args()
    base=args.project/'benchmarks/five_suite_20261128';assets=base/'training_assets/magicbrush_clip_text_v1'
    os.environ['QWEN_PIXEL_RUNTIME_ROOT']=str(base)
    from runtime_bootstrap import configure
    configure();sys.path.insert(0,str(base/'runtime/metric_text_site'))
    from metric_vendor.openai_simple_tokenizer import SimpleTokenizer
    from transformers import CLIPTokenizer
    import ftfy,wcwidth
    source=json.loads((assets/'source_manifest.json').read_text())
    for name,item in source['files'].items():
        if sha(assets/name)!=item['sha256']:raise ValueError('Official caption/tokenizer bytes changed')
    models=json.loads((base/'training_assets/metric_models/verified_manifest.json').read_text())
    clip=next(m for m in models['models']if m['repo']=='openai/clip-vit-base-patch32');folder=Path(clip['folder'])
    bpe=assets/'bpe_simple_vocab_16e6.txt.gz';bpe.write_bytes(gzip.compress((folder/'merges.txt').read_bytes(),mtime=0))
    tokenizer=SimpleTokenizer(str(bpe));vocab=json.loads((folder/'vocab.json').read_text())
    if tokenizer.encoder!=vocab:raise ValueError('Original CLIP vocabulary differs from pinned checkpoint')
    hf=CLIPTokenizer.from_pretrained(folder,local_files_only=True)
    tasks_file=base/'inputs/magicbrush_test/tasks.jsonl';tasks=[json.loads(x)for x in tasks_file.read_text().splitlines()]
    local=json.loads((assets/'local_descriptions.json').read_text())
    turns=json.loads((assets/'edit_turns.json').read_text());by_output={r['output']:r for r in turns}
    if len(tasks)!=1053 or len(by_output)!=1053:raise ValueError('Official all-turn caption coverage differs')
    rows=[];long=[];empty=[]
    for task in tasks:
        session=task['official_session'];name=f"{session}-output{task['turn_index']}.png"
        original=by_output[name]
        if original['instruction']!=task['instruction']:raise ValueError('Official metadata instruction differs for '+task['id'])
        caption=local[session][name]
        if not isinstance(caption,str):raise ValueError('Non-string original local caption')
        if not caption.strip():empty.append(task['id'])
        ids=tokenizer.encode(caption)
        if ids!=hf.encode(caption,add_special_tokens=False):raise ValueError('CLIP tokenizer differs for '+task['id'])
        sequence=[tokenizer.encoder['<|startoftext|>'],*ids,tokenizer.encoder['<|endoftext|>']]
        if len(sequence)>77:long.append(task['id'])
        rows.append({'case_id':task['id'],'official_output_name':name,'caption':caption,'source_sha256':task['source_sha256'],
                     'reference_sha256':task['reference_sha256'],'token_ids':sequence,'tokens':len(sequence),
                     'empty_original_caption':not bool(caption.strip())})
    if long:raise ValueError('Official CLIP tokenizer would overflow for '+str(long[:5]))
    path=assets/'captions.jsonl';path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n'for r in rows))
    value={'status':'passed','updated':time.time(),'protocol':'official_magicbrush_local_caption_clip_tokenizer_v1',
           'cases':len(rows),'vocabulary_size':len(vocab),'tasks_sha256':sha(tasks_file),'captions_sha256':sha(path),
           'dataset_revision':source['dataset_revision'],'clip_code_commit':source['clip_code_commit'],
           'clip_model_revision':clip['revision'],'original_bpe_sha256':sha(bpe),
           'ftfy_version':ftfy.__version__,'wcwidth_version':wcwidth.__version__,
           'tokenizer_matches_all_captions':True,'instruction_metadata_matches':True,'overflow_cases':len(long),
           'empty_original_caption_cases':empty,'empty_caption_policy':'preserve official empty string; original tokenizer yields BOS/EOS only',
           'caption_policy':'original official local descriptions; no teacher rewrite; evaluation only'}
    (assets/'validation.json').write_text(json.dumps(value,indent=2)+'\n');print(json.dumps(value),flush=True)


if __name__=='__main__':main()
