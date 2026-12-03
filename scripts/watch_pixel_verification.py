"""Verify complete current SFT/RL evaluations and publish only bound final receipts."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

CODE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(CODE/'benchmarks/five_suite_20261128'))
from verify_pixel_checkpoint_eval import verify,checkpoint_score_folder
from score_current_checkpoints import current_models


def read(path):
    try:return json.loads(Path(path).read_text())
    except FileNotFoundError:return {}


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)


def main():
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--once',action='store_true')
    p.add_argument('--interval',type=int,default=60);a=p.parse_args()
    base=a.project/'benchmarks/five_suite_20261128';seen={}
    while True:
        for name in current_models(base):
            folder=base/'runs/editval200_v1'/name;source=read(folder/'checkpoint_source.json')
            if (not read(folder/'generation_summary.json').get('complete')
                    or read(folder/'worker_exit.json').get('exit_code')!=0
                    or read(folder/'generation_exit.json').get('exit_code')!=0):continue
            final=folder/'verified_final_evaluation.json'
            if final.exists():continue
            score_folder=checkpoint_score_folder(base,name)
            files=sorted(score_folder.glob('*.json'))
            if len(files)!=200:continue
            digest=hashlib.sha256(b''.join(p.read_bytes() for p in files)).hexdigest()
            if seen.get(name)==digest:continue
            seen[name]=digest
            references=['GPT-6.1-Sol','Qwen-Image-2.1','Qwen3.8-27B',
                'SFT-Qwen3.8-27B-core_sft_full_v3-e1.00-step10060-vllm032-v1',
                'SFT-Qwen3.8-27B-full_sft27_native_fsdp8_v2-e1.00-step2515-vllm032']
            pointer=read(base/'runs/current_full_sft27_training.json')
            if source['method']=='full_parameter_grpo':
                references.append(f"SFT-Qwen3.8-27B-{pointer['run_name']}-e2.00-step5030-vllm032")
            try:
                receipt=verify(a.project,folder,source['method'],references)
                path=a.out/name/(str(time.time_ns())+'.json');write(path,receipt)
                if receipt['final_comparison_ready']:
                    statuses=receipt['canonical_statuses']
                    summary={'name':name,'scheduled':200,'completed':200,'recorded':200,
                        'judged':statuses.get('judged',0),'method_failures':statuses.get('method_failure',0),
                        'execution_budget_failures':statuses.get('execution_budget_failure',0),
                        'image_pass':receipt['strict_success'],'overall_pass_rate':receipt['overall_pass_rate'],
                        'final_comparison_ready':True,'tasks_sha256':receipt['tasks_sha256'],'backend':'vllm',
                        'judge_protocol':'paper_gpt56sol_two_image_low_v3; four grades>=4 and target_extent_complete=true',
                        'method':source['method'],'verification_receipt_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                        'verification_receipt_relpath':str(path.relative_to(base/'runs')),'source_image_clusters':158,
                        'paired_comparisons':receipt['paired_comparisons'],'updated':time.time(),
                        **{k:source.get(k) for k in ['step','dataset_passes','optimizer_updates','training_rows','training_data_sha256']}}
                    write(final,summary)
                    print(json.dumps({'name':name,'completed':200,'image_pass':summary['image_pass'],
                        'overall_pass_rate':summary['overall_pass_rate']}),flush=True)
                else:print(json.dumps({'name':name,'status':'pending','pending_cases':len(receipt['pending_cases'])}),flush=True)
            except Exception as exc:
                write(a.out/name/(str(time.time_ns())+'.error.json'),{'status':'verification_failed',
                    'error':type(exc).__name__+': '+str(exc)[:800],'score_snapshot_sha256':digest})
                print(json.dumps({'name':name,'status':'verification_failed','error':str(exc)[:500]}),flush=True)
        if a.once:return
        time.sleep(a.interval)


if __name__=='__main__':main()
