"""Verify saved single-call checkpoint outcomes without generating any new reply."""
import argparse
import collections
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import time

CODE=Path(__file__).resolve().parents[2]
sys.dont_write_bytecode=True
from pixel_paired_statistics import paired,holm

FIELDS=['instruction_adherence','preservation','visual_quality','target_extent_score']
PROTOCOL='paper_gpt56sol_two_image_low_v3'


def read(path):
    try:return json.loads(Path(path).read_text())
    except FileNotFoundError:return {}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def strict(score):
    judge=score.get('judge',{})
    if not all(type(judge.get(k)) in (int,float) and math.isfinite(judge[k]) and 1<=judge[k]<=5 for k in FIELDS):
        raise ValueError('Invalid or missing frozen judge dimensions')
    if type(judge.get('target_extent_complete')) is not bool:raise ValueError('Missing complete target verdict')
    return all(judge[k]>=4 for k in FIELDS) and judge['target_extent_complete'] is True


def checkpoint_score_folder(base,name):
    pointer=read(Path(base)/'runs/current_full_sft27_training.json')
    configured=pointer.get('scorer_output')
    if configured:
        folder=Path(configured)/'editval'/name
        if folder.exists():
            if not folder.resolve().is_relative_to((Path(base)/'runs').resolve()):raise ValueError('Scoring path leaves campaign')
            return folder
    return Path(base)/'runs/paper_checkpoint_scores_v3/editval'/name


def classifier(base):
    folder=base/'training_code/16fdcf0699da26da8fcab7ef747a7ba5e29e41e4/benchmarks/five_suite_20261128'
    sys.path.insert(0,str(folder));sys.path.insert(0,str(folder.parents[1]/'scripts'))
    spec=importlib.util.spec_from_file_location('frozen_pixel_verdict',folder/'reconcile_editval_scores.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module.classify


def supplement_code_failure(verdict,generation,case):
    """Close an omitted Python mapping error only with complete saved evidence."""
    execution=generation.get('execution') or {};meta=generation.get('call_metadata') or {}
    error=str(execution.get('error','')).strip()
    if (verdict.get('status')=='execution_pending' and execution.get('status')=='failed'
            and error.startswith('Traceback (most recent call last):') and 'run.py' in error
            and error.splitlines()[-1].startswith('KeyError:')
            and meta.get('finish_reason')=='stop' and meta.get('truncated') is False
            and meta.get('output_tokens',0)>0
            and (case/'program.py').is_file() and (case/'visible_answer.txt').is_file()):
        return {'status':'method_failure','image_pass':False,'reason':error,
                'failure_kind':'unhandled_mapping_key_in_generated_program','completed_response_evidence':True}
    return verdict


def saved_outcome(task,folder,score,classify,project,require_case_output=True):
    case=folder/'cases'/task['id'];generation=read(case/'result.json')
    verdict=classify(task,generation,score,case)
    verdict=supplement_code_failure(verdict,generation,case)
    if score and (score.get('case_id')!=task['id'] or score.get('model')!=folder.name):
        raise ValueError('Score model/case identity mismatch')
    if verdict['status']=='judged':
        output=Path(generation.get('image') or generation.get('execution',{}).get('output',''))
        if not output.is_absolute():output=Path(project)/output
        allowed=case if require_case_output else Path(project)
        if not output.resolve().is_relative_to(allowed.resolve()) or not output.is_file():
            raise ValueError('Scored output belongs to another case or is missing')
        if (score.get('judge_protocol')!=PROTOCOL or score.get('source_sha256')!=task['source_sha256']
                or score.get('output_sha256')!=sha(output)):
            raise ValueError('Scored image hash/protocol mismatch')
        verdict['image_pass']=strict(score)
    return verdict,generation


def verify(project,folder,method,reference_names):
    project=Path(project).resolve();base=project/'benchmarks/five_suite_20261128';folder=Path(folder).resolve()
    task_path=base/'inputs/editval200_v1/tasks.jsonl';tasks=[json.loads(l) for l in task_path.read_text().splitlines()]
    ids=[t['id'] for t in tasks];task_sha=sha(task_path)
    if len(ids)!=200 or len(set(ids))!=200 or len({t['source_sha256'] for t in tasks})!=158:
        raise ValueError('Frozen 200-case /158-source denominator changed')
    freeze=read(task_path.parent/'manifest.json')
    if freeze.get('tasks_sha256')!=task_sha:raise ValueError('Validation task bytes changed')
    identity=read(folder/'eval_run.json');source=read(folder/'checkpoint_source.json')
    if (identity.get('name')!=folder.name or identity.get('scheduled')!=200
            or set(identity.get('case_ids',[]))!=set(ids) or len(identity.get('case_ids',[]))!=200
            or identity.get('tasks_sha256')!=task_sha or identity.get('backend')!='vllm'
            or identity.get('outputs_per_case')!=1 or identity.get('max_new_tokens')!=6144
            or identity.get('temperature')!=0 or identity.get('no_target_input') is not True
            or source.get('method')!=method or source.get('checkpoint')!=identity.get('model')):
        raise ValueError('Evaluation source or single-greedy protocol mismatch')
    checkpoint=Path(identity['model']);marked=read(checkpoint/'checkpoint_complete.json')
    model_identity=read(checkpoint/'training_identity.json')
    ready=read(folder/'model_ready.json')
    if (ready.get('model')!=identity['model'] or ready.get('tasks_sha256')!=task_sha
            or model_identity.get('all_parameters_trainable') is not True
            or model_identity.get('initialized_from_adapter') is not False
            or model_identity.get('trainable_parameters')!=27356728560):
        raise ValueError('Full-model load/parameter identity is not verified')
    if not marked.get('full_model') or not marked.get('includes_vision'):raise ValueError('Incomplete full model')
    if method=='full_parameter_sft' and (source.get('step')!=marked.get('step')
            or source.get('training_data_sha256')!='1622eaa7d7b0058d2ba1c6f720c969af9ac642fbdd17284c2996429171a5105f'):
        raise ValueError('Wrong full-SFT source')
    if method=='full_parameter_grpo' and source.get('optimizer_updates')!=marked.get('optimizer_updates'):
        raise ValueError('Wrong full-RL update checkpoint')
    if method=='full_parameter_grpo':
        gradient=read(checkpoint.parent/'gradient_check.json')
        if not (gradient.get('nonzero_update') is True and gradient.get('includes_vision') is True
                and gradient.get('reference_unchanged') is True):
            raise ValueError('RL checkpoint lacks a genuine full update/reference canary')
    classify=classifier(base);outcomes=[];hashes=[];pending=[];passed={}
    score_root=checkpoint_score_folder(base,folder.name)
    if {p.name for p in (folder/'cases').iterdir() if p.is_dir()}!=set(ids):raise ValueError('Generation case inventory mismatch')
    for task in tasks:
        if sha(task['image'])!=task['source_sha256']:raise ValueError('Source image bytes changed')
        case=folder/'cases'/task['id'];score=read(score_root/(task['id']+'.json'))
        verdict,generation=saved_outcome(task,folder,score,classify,project)
        names=['visible_answer.txt','result.json','call_metadata.json','input_identity.json','call_started.json']
        if all((case/n).is_file() for n in names):
            meta=read(case/'call_metadata.json');input_id=read(case/'input_identity.json');started=read(case/'call_started.json')
            if (started.get('calls')!=1 or meta.get('backend')!='vllm' or not 0<meta.get('output_tokens',0)<=6144
                    or meta.get('input_tokens')!=input_id.get('hf_input_tokens')
                    or len(input_id.get('hf_input_ids_sha256',''))!=64 or (case/'input_mismatch.json').exists()):
                raise ValueError('Saved completion/input identity mismatch')
            hashes.append({'id':task['id'],**{n:sha(case/n) for n in names},
                'program_sha256':sha(case/'program.py') if (case/'program.py').is_file() else None,
                'score_sha256':sha(score_root/(task['id']+'.json')) if score else None})
        else:
            verdict={'status':'generation_pending','reason':'Required single-call evidence missing'}
        if generation and generation.get('model')!=folder.name:raise ValueError('Generation belongs to another model')
        if verdict['status'] in ('judged','method_failure','execution_budget_failure'):
            passed[task['id']]=verdict.get('image_pass') is True
        else:pending.append({'id':task['id'],**verdict})
        outcomes.append({'id':task['id'],'source_sha256':task['source_sha256'],
            'benchmark':task['benchmark'],'edit_type':task['edit_type'],**verdict})
    counts=dict(collections.Counter(o['status'] for o in outcomes))
    generation_done=read(folder/'generation_summary.json').get('complete') is True
    exit_done=read(folder/'worker_exit.json').get('exit_code')==0 and read(folder/'generation_exit.json').get('exit_code')==0
    complete=len(passed)==200 and not pending and generation_done and exit_done
    receipt={'name':folder.name,'method':method,'scheduled':200,'completed':len(passed),
        'tasks_sha256':task_sha,'source_image_clusters':158,'canonical_statuses':counts,
        'strict_success':sum(passed.values()),'pending_cases':pending,'single_call_input_identity_verified':len(hashes)==200,
        'source_image_bytes_verified':True,'scored_output_hashes_verified':True,'outcomes':outcomes,'case_hashes':hashes,
        'final_comparison_ready':complete,'overall_pass_rate':sum(passed.values())/200 if complete else None,
        'verification_script_sha256':sha(__file__),'checked_at':time.time()}
    comparisons={}
    if complete:
        for name in reference_names:
            other=base/'runs/editval200_v1'/name
            scores=checkpoint_score_folder(base,name) if name.startswith(('SFT-','RL-')) else base/'runs/paper_scores_v3/editval'/name
            truth={};missing=[]
            for task in tasks:
                verdict,_=saved_outcome(task,other,read(scores/(task['id']+'.json')),classify,project,False)
                if verdict['status'] in ('judged','method_failure','execution_budget_failure'):truth[task['id']]=verdict.get('image_pass') is True
                else:missing.append(task['id'])
            comparisons[name]=paired(tasks,passed,truth) if not missing else {'status':'reference_pending','case_ids':missing}
        ready={k:v for k,v in comparisons.items() if v['status']=='paired_verified'}
        case_adjust=holm({k:v['mcnemar_exact_two_sided_p'] for k,v in ready.items()})
        cluster_adjust=holm({k:v['source_image_cluster_exact_two_sided_p'] for k,v in ready.items()})
        for name,value in ready.items():value.update(holm_adjusted_p=case_adjust[name],source_image_cluster_holm_adjusted_p=cluster_adjust[name])
    receipt['paired_comparisons']=comparisons
    return receipt


def main():
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True);p.add_argument('--evaluation',type=Path,required=True)
    p.add_argument('--method',choices=['full_parameter_sft','full_parameter_grpo'],required=True)
    p.add_argument('--reference',action='append',default=[]);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():raise ValueError('Preserve previous verification; use a fresh receipt path')
    value=verify(a.project,a.evaluation,a.method,a.reference)
    a.out.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({k:v for k,v in value.items() if k not in ('outcomes','case_hashes','pending_cases','paired_comparisons')}))


if __name__=='__main__':main()
