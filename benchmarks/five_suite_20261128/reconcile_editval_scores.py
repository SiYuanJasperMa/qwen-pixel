"""Close full denominators using saved completion and execution evidence only."""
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


def classify(task,generation,score):
    if not generation:return {'status':'generation_pending'}
    if generation.get('source_sha256')!=task['source_sha256']or generation.get('instruction')!=task['instruction']:
        raise ValueError('Generation does not match frozen case '+task['id'])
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
    infrastructure=['TimeoutExpired','MemoryError','FileNotFoundError','No space left','quota exceeded',
                    'Resource temporarily unavailable','Execution slot','Connection broken']
    if any(x in error for x in infrastructure):return {'status':'execution_pending','reason':error[:500]}
    code_error=any(x in error for x in ['ValueError','TypeError','NameError','AttributeError','SyntaxError','cv2.error','IndexError','AxisError','OverflowError'])
    if code_error or generation.get('error_type')in('ValueError','SyntaxError','JSONDecodeError')or meta.get('truncated'):
        return {'status':'method_failure','image_pass':False,'reason':error[:1000],
                'completed_response_evidence':True}
    return {'status':'execution_pending','reason':error[:500]}


def main():
    while True:
        tasks=[json.loads(x)for x in (BASE/'inputs/editval200_v1/tasks.jsonl').read_text().splitlines()]
        identity=read(SCORES/'identity.json')
        if not identity:time.sleep(15);continue
        models=['GPT-6.1-Sol','Qwen-Image-2.1','Qwen3.8-27B','Qwen3.5-9B','Qwen-Pixel-SFT-27B']
        models.extend(p.name for p in (BASE/'runs/editval200_v1').glob('SFT-*')if p.is_dir())
        summary={'updated':time.time(),**identity,'denominator_policy':'judged outcomes plus confirmed code failures; service failures pending',
                 'suites':{'editval':{'scheduled':len(tasks),'models':{}}}}
        for model in models:
            rows=[]
            for task in tasks:
                generated=read(BASE/'runs/editval200_v1'/model/'cases'/task['id']/'result.json')
                score_root=BASE/'runs/paper_checkpoint_scores_v3'if model.startswith('SFT-')else SCORES
                score=read(score_root/'editval'/model/(task['id']+'.json'))
                verdict=classify(task,generated,score)
                row={'case_id':task['id'],'source_sha256':task['source_sha256'],**verdict}
                write(SCORES/'reconciled'/model/(task['id']+'.json'),row);rows.append(row)
                # Recovering a transport case can create a new output. Preserve the
                # old unavailable record and let the scorer consume that output.
                if verdict['status']=='score_pending'and score.get('status')=='output_unavailable':
                    old=SCORES/'editval'/model/(task['id']+'.json')
                    archive=old.parent/'unavailable_history'/old.name
                    archive.parent.mkdir(exist_ok=True)
                    if not archive.exists():old.rename(archive)
            graded=[r for r in rows if r['status']=='judged']
            failed=sum(r['status']=='method_failure'for r in rows)
            done=len(graded)+failed;passed=sum(r.get('image_pass')is True for r in graded)
            pending={status:sum(r['status']==status for r in rows)for status in
                     ['generation_pending','score_pending','service_pending','execution_pending']}
            summary['suites']['editval']['models'][model]={'recorded':len(tasks)-pending['generation_pending'],
                'judged':len(graded),'image_pass':passed,'method_failures':failed,'completed':done,**pending,
                'mean_score_on_judged':sum(r['mean_score']for r in graded)/len(graded)if graded else None,
                'overall_pass_rate':passed/len(tasks)if done==len(tasks)else None,'final_comparison_ready':done==len(tasks)}
        write(SCORES/'reconciled_summary.json',summary)
        print(json.dumps({'updated':summary['updated'],'models':summary['suites']['editval']['models']}),flush=True)
        time.sleep(60)


if __name__=='__main__':main()
