"""Score existing outputs under one declared judge; never generate editing answers."""
from __future__ import annotations
import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from concurrent.futures import ThreadPoolExecutor,as_completed

BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1];sys.path.insert(0,str(ROOT))
from pixel.paper_judge import judge


def read(path):
    try:return json.loads(path.read_text())
    except(FileNotFoundError,json.JSONDecodeError):return {}


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2));os.replace(temporary,path)


def current_models(base):
    base=Path(base)
    pointer=read(base/'runs/current_full_sft27_training.json')
    phase=read(base/'runs/FULL_RL27_PHASE_PLAN_20261203.json')
    current=pointer.get('run_name');rl_name=phase.get('run_name')
    names=[]
    for folder in sorted((base/'runs/editval200_v1').iterdir()):
        if not folder.is_dir():continue
        final=read(folder/'verified_final_evaluation.json')
        if final.get('final_comparison_ready') is True and final.get('completed')==200:continue
        source=read(folder/'checkpoint_source.json')
        checkpoint=Path(source.get('checkpoint',''))
        marker=read(checkpoint/'checkpoint_complete.json')
        if not (marker.get('full_model') is True and marker.get('includes_vision') is True):continue
        if (current and folder.name.startswith('SFT-') and source.get('method')=='full_parameter_sft'
                and checkpoint.parent==base/'runs'/current/'train'
                and source.get('step')==marker.get('step') and source.get('step') in (3773,5030)):
            names.append(folder.name)
        if (rl_name and folder.name.startswith('RL-') and source.get('method')=='full_parameter_grpo'
                and checkpoint.parent==base/'runs'/rl_name/'train'
                and source.get('optimizer_updates')==marker.get('optimizer_updates')
                and source.get('optimizer_updates') in (25,50,100)):
            identity=read(checkpoint/'training_identity.json')
            if (identity.get('all_parameters_trainable') is True and identity.get('initialized_from_adapter') is False
                    and identity.get('trainable_parameters')==27356728560):
                names.append(folder.name)
    return names


def main():
    p=argparse.ArgumentParser();p.add_argument('--judge-model',required=True);p.add_argument('--canary-dir',type=Path,required=True)
    p.add_argument('--scope',choices=['editval','formal','checkpoints'],default='editval');p.add_argument('--workers',type=int,default=16)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--models',nargs='+')
    p.add_argument('--exit-when-complete',action='store_true')
    args=p.parse_args()
    deadline=time.time()+7200
    while not(args.canary_dir/'passed.json').exists():
        if time.time()>deadline:raise TimeoutError('Judge canary did not pass; scoring was not started')
        time.sleep(15)
    canary=read(args.canary_dir/'no_op.json')
    if canary.get('judge_model')!=args.judge_model:raise ValueError('Canary belongs to a different judge model')
    if canary['judge_protocol'].endswith('_two_image_low_v3'):
        from pixel.paper_judge_v3 import judge as judge_function
    else:
        from pixel.paper_judge import judge as judge_function
    identity={'judge_model':args.judge_model,'judge_protocol':canary['judge_protocol'],
              'scope':args.scope,'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    old=read(args.out/'identity.json')
    if old and old!=identity:raise ValueError('Do not mix scorer identities')
    write(args.out/'identity.json',identity)
    print(json.dumps({'SCORER_READY':identity}),flush=True)
    models=['GPT-6.1-Sol','Qwen-Image-2.1','Qwen3.8-27B','Qwen3.5-9B','Qwen-Pixel-SFT-27B'] if args.scope=='editval' else ['GPT-6.1-Sol','GPT-6.2-Sol','DeepSeek-V4.1-Flash','GLM-5.4','Qwen-Image-2.1','Qwen3.8-27B','Qwen3.5-9B']
    def score(suite,model,task,generation,destination):
        previous=read(destination)
        row={'case_id':task['id'],'model':model,'benchmark':task.get('benchmark'),
             'instruction':task['instruction'],
             'source_sha256':task['source_sha256'],'judge_protocol':identity['judge_protocol'],
             'attempts':previous.get('attempts',0)+1,'updated':time.time()}
        output=generation.get('image')or(generation.get('execution')or{}).get('output')
        try:
            if generation.get('source_sha256')!=task['source_sha256']or generation.get('instruction')!=task['instruction']:
                raise ValueError('Generation input differs from frozen task')
            if not output or not Path(output).is_file():
                meta=generation.get('call_metadata')or generation.get('usage')or{}
                folder=Path(generation['_record_path']).parent
                completed=('output_tokens'in meta or 'finish_reason'in meta or
                           (folder/'visible_answer.txt').exists()or(folder/'answer.json').exists())
                row.update(status='method_failure'if completed else'output_unavailable',
                           generation_status=generation.get('status'),completed_response_evidence=completed)
                if completed:row['image_pass']=False
            else:
                row.update(judge_function(task['image'],output,task['instruction'],model=args.judge_model),status='judged',output=output)
        except Exception as exc:
            row.update(status='score_pending',error_type=type(exc).__name__,error=str(exc)[:500])
        write(destination,row)
        print(json.dumps({'scope':suite,'model':model,'case':task['id'],'status':row['status'],'pass':row.get('image_pass')}),flush=True)
    while True:
        suites=['editval'] if args.scope in('editval','checkpoints') else ['magicbrush','emu_edit','gedit','pie_bench','imgedit']
        if args.scope=='checkpoints':
            models=args.models or current_models(BASE)
        pending=[];summary={'updated':time.time(),**identity,'suites':{}}
        for suite in suites:
            source=BASE/('inputs/editval200_v1/tasks.jsonl' if suite=='editval' else 'inputs/imgedit_singleturn/tasks.jsonl' if suite=='imgedit' else f'inputs/{suite}_test/tasks.jsonl')
            if not source.exists():continue
            tasks=[json.loads(x)for x in source.read_text().splitlines()if x.strip()]
            summary['suites'][suite]={'scheduled':len(tasks),'models':{},'tasks_sha256':hashlib.sha256(source.read_bytes()).hexdigest()}
            for model in models:
                for task in tasks:
                    destination=args.out/suite/model/(task['id']+'.json');old=read(destination)
                    if old.get('status')in('judged','method_failure'):
                        if old['source_sha256']!=task['source_sha256']or old.get('instruction')!=task['instruction']:
                            raise ValueError('Stored score input differs from current frozen task')
                        continue
                    if old and old.get('status')=='score_pending'and(old.get('attempts',0)>=3 or time.time()-old.get('updated',0)<600):continue
                    if suite=='editval':path=BASE/'runs/editval200_v1'/model/'cases'/task['id']/'result.json'
                    elif model.startswith('Qwen'):
                        names={'Qwen-Image-2.1':'qwenimage21_imgedit_v1','Qwen3.8-27B':'native_qwen27_imgedit_v1','Qwen3.5-9B':'native_qwen9_instruct_imgedit_v1'}
                        path=BASE/'runs'/names[model]/'cases'/task['id']/'result.json' if suite=='imgedit' else BASE/'runs/official_qwen_benchmarks'/suite/model/'cases'/task['id']/'result.json'
                    else:path=BASE/'runs/teacher_imgedit_v4'/model/task['id']/'result.json' if suite=='imgedit' else BASE/'runs/official_teacher_benchmarks'/suite/model/task['id']/'result.json'
                    generation=read(path)
                    if generation:
                        generation['_record_path']=str(path)
                        pending.append((suite,model,task,generation,destination))
                rows=[read(p)for p in (args.out/suite/model).glob('*.json')]
                graded=[r for r in rows if r.get('status')=='judged']
                method_failures=sum(r.get('status')=='method_failure'for r in rows)
                complete=len(graded)+method_failures==len(tasks)
                passes=sum(r.get('image_pass') is True for r in graded)
                summary['suites'][suite]['models'][model]={'recorded':len(rows),'judged':len(graded),'image_pass':passes,
                    'score_pending':sum(r.get('status')=='score_pending'for r in rows),
                    'output_unavailable':sum(r.get('status')=='output_unavailable'for r in rows),
                    'method_failures':method_failures,
                    'mean_score_on_judged':sum(r['mean_score']for r in graded)/len(graded)if graded else None,
                    'overall_pass_rate':passes/len(tasks)if complete else None,
                    'final_comparison_ready':complete}
        write(args.out/'summary.json',summary)
        if args.exit_when_complete and models and summary['suites'] and all(
                entry.get('final_comparison_ready') is True
                for suite in summary['suites'].values()
                for entry in suite['models'].values()):
            print(json.dumps({'SCORER_COMPLETE':True,'models':models}),flush=True)
            return
        if pending:
            with ThreadPoolExecutor(max_workers=args.workers)as pool:
                for future in as_completed([pool.submit(score,*row)for row in pending]):future.result()
        time.sleep(20)


if __name__=='__main__':main()
