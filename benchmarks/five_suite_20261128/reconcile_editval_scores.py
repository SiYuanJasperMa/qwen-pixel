"""Close full denominators using saved completion and execution evidence only."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

BASE=Path(__file__).resolve().parent
SCORES=BASE/'runs/paper_scores_v3'


def read(path):
    try:return json.loads(path.read_text())
    except(FileNotFoundError,json.JSONDecodeError):return {}


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,ensure_ascii=False,indent=2));os.replace(temp,path)


def classify(task,generation,score,case_folder=None):
    if not generation:return {'status':'generation_pending'}
    if generation.get('source_sha256')!=task['source_sha256']or generation.get('instruction')!=task['instruction']:
        raise ValueError('Generation does not match frozen case '+task['id'])
    if generation.get('status')=='reserved_parallel_generation'and generation.get('parallel_manifest_sha256'):
        return {'status':'generation_pending','reason':'disjoint evaluation shard reserved; no model reply yet'}
    if score.get('status')=='judged':
        if score['source_sha256']!=task['source_sha256']:raise ValueError('Scored source mismatch')
        return {'status':'judged','image_pass':score['image_pass'],'mean_score':score['mean_score'],
                'judge_protocol':score['judge_protocol']}
    output=generation.get('image')or(generation.get('execution')or{}).get('output')
    if output:return {'status':'score_pending'}
    meta=generation.get('call_metadata')or{}
    completed='output_tokens'in meta or meta.get('finish_reason')=='stop'
    execution=generation.get('execution')or{}
    error=str(generation.get('error')or execution.get('error')or'')
    if not completed:return {'status':'service_pending','reason':error[:500]}
    try:
        from generation_protocol_failures import confirmed_protocol_failure
    except ModuleNotFoundError:
        import sys
        sys.path.append(str(BASE.parents[1] / 'scripts'))
        from generation_protocol_failures import confirmed_protocol_failure
    protocol_error=confirmed_protocol_failure(generation)
    if protocol_error:
        return {'status':'method_failure','image_pass':False,'reason':error[:1000],
                'failure_kind':protocol_error,'completed_response_evidence':True}
    if case_folder is not None:
        from execution_budget_verdict import confirmed_budget_failure
        confirmed=confirmed_budget_failure(task,generation,case_folder)
        if confirmed:return confirmed
    if 'ImageFont.truetype'in error and 'arial.ttf'in error and 'cannot open resource'in error:
        return {'status':'method_failure','image_pass':False,'reason':error[:1000],
                'failure_kind':'unhandled_font_dependency_in_generated_code','completed_response_evidence':True}
    infrastructure=['TimeoutExpired','MemoryError','FileNotFoundError','No space left','quota exceeded',
                    'Resource temporarily unavailable','Execution slot','Connection broken']
    if any(x in error for x in infrastructure):return {'status':'execution_pending','reason':error[:500]}
    code_error=any(x in error for x in ['ValueError','TypeError','NameError','UnboundLocalError','AttributeError','SyntaxError','cv2.error','IndexError','AxisError','OverflowError'])
    if code_error or generation.get('error_type')in('ValueError','SyntaxError','JSONDecodeError')or meta.get('truncated'):
        return {'status':'method_failure','image_pass':False,'reason':error[:1000],
                'completed_response_evidence':True}
    return {'status':'execution_pending','reason':error[:500]}


def main():
    global BASE,SCORES
    parser=argparse.ArgumentParser()
    parser.add_argument('--project',type=Path)
    parser.add_argument('--once',action='store_true')
    args=parser.parse_args()
    if args.project:BASE=args.project/'benchmarks/five_suite_20261128'
    SCORES=BASE/'runs/paper_scores_v3'
    while True:
        tasks=[json.loads(x)for x in (BASE/'inputs/editval200_v1/tasks.jsonl').read_text().splitlines()]
        identity=read(SCORES/'identity.json')
        if not identity:time.sleep(15);continue
        models=['GPT-6.1-Sol','Qwen-Image-2.1','Qwen3.8-27B','Qwen3.5-9B','Qwen-Pixel-SFT-27B']
        models.extend(p.name for p in (BASE/'runs/editval200_v1').glob('SFT-*')if p.is_dir())
        summary={'updated':time.time(),**identity,'reconciler_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 'denominator_policy':'judged outcomes plus confirmed code failures and proven execution-budget failures; service/unknown execution pending',
                 'suites':{'editval':{'scheduled':len(tasks),'models':{}}}}
        for model in models:
            rows=[]
            for task in tasks:
                case_folder=BASE/'runs/editval200_v1'/model/'cases'/task['id']
                generated=read(case_folder/'result.json')
                score_root=BASE/'runs/paper_checkpoint_scores_v3'if model.startswith('SFT-')else SCORES
                score=read(score_root/'editval'/model/(task['id']+'.json'))
                verdict=classify(task,generated,score,case_folder)
                row={'case_id':task['id'],'source_sha256':task['source_sha256'],**verdict}
                write(SCORES/'reconciled_v2'/model/(task['id']+'.json'),row);rows.append(row)
                # Recovering a transport case can create a new output. Preserve the
                # old unavailable record and let the scorer consume that output.
                if verdict['status']=='score_pending'and score.get('status')=='output_unavailable':
                    old=score_root/'editval'/model/(task['id']+'.json')
                    archive=old.parent/'unavailable_history'/old.name
                    archive.parent.mkdir(exist_ok=True)
                    if old.exists()and not archive.exists():old.rename(archive)
            graded=[r for r in rows if r['status']=='judged']
            failed=sum(r['status']=='method_failure'for r in rows)
            budget_failed=sum(r['status']=='execution_budget_failure'for r in rows)
            done=len(graded)+failed+budget_failed;passed=sum(r.get('image_pass')is True for r in graded)
            pending={status:sum(r['status']==status for r in rows)for status in
                     ['generation_pending','score_pending','service_pending','execution_pending']}
            summary['suites']['editval']['models'][model]={'recorded':len(tasks)-pending['generation_pending'],
                'judged':len(graded),'image_pass':passed,'method_failures':failed,
                'execution_budget_failures':budget_failed,'completed':done,**pending,
                'mean_score_on_judged':sum(r['mean_score']for r in graded)/len(graded)if graded else None,
                'overall_pass_rate':passed/len(tasks)if done==len(tasks)else None,'final_comparison_ready':done==len(tasks)}
        write(SCORES/'reconciled_v2_summary.json',summary)
        print(json.dumps({'updated':summary['updated'],'models':summary['suites']['editval']['models']}),flush=True)
        if args.once:break
        time.sleep(60)


if __name__=='__main__':main()
