"""Evaluate 9B checkpoints while allowing small existing metric allocations."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--step',type=int,required=True);args=p.parse_args()
    project=Path(os.environ['QWEN_PIXEL_PROJECT']);base=project/'benchmarks/five_suite_20261128'
    config=json.loads((args.checkpoint/'run_state.json').read_text());training=config['arguments']
    frozen=json.loads((Path(training['data']).parent/'manifest.json').read_text());rows=frozen['training_rows']
    exposure=args.step*training['accum']/rows
    run=Path(training['output']).parent.name
    name=f'SFT-{Path(training["model"]).name}-{run}-e{exposure:.2f}-step{args.step}'
    out=base/'runs/editval200_v1'/name;out.mkdir(parents=True,exist_ok=True)
    evidence={'checkpoint':str(args.checkpoint),'step':args.step,'dataset_passes':exposure,
              'training_rows':rows,'training_data_sha256':frozen['train_sha256'],
              'code_commit':os.environ['QWEN_PIXEL_CODE_COMMIT'],
              'metric_resident_limit_mib':4096,'validation_model':training['model']}
    (out/'checkpoint_source.json').write_text(json.dumps(evidence,indent=2))
    gpu=int(os.environ.get('QWEN_PIXEL_CHECKPOINT_GPU','3'))
    lock=base/'runtime'/f'checkpoint_eval_gpu{gpu}.lock';lock.parent.mkdir(parents=True,exist_ok=True)
    with lock.open('a')as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        deadline=time.time()+172800
        while True:
            value=subprocess.check_output(['nvidia-smi',f'--id={gpu}','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip()
            if int(value)<4096:break
            if time.time()>deadline:raise TimeoutError('Checkpoint evaluation GPU unavailable')
            time.sleep(30)
        script=Path(__file__).resolve().parents[1]/'benchmarks/five_suite_20261128/eval_editval_v2.py'
        command=[sys.executable,str(script),'--backend','local','--name',name,'--model',training['model'],
                 '--adapter',str(args.checkpoint),'--gpu',str(gpu),'--generation-only',
                 '--tasks',str(base/'inputs/editval200_v1/tasks.jsonl'),'--out',str(out)]
        print(json.dumps({'checkpoint_evaluation_command':command}),flush=True)
        code=subprocess.call(command)
        (out/'generation_exit.json').write_text(json.dumps({'exit_code':code,'finished':time.time()},indent=2))
        if code:raise RuntimeError('Checkpoint generation failed; inspect saved outputs')


if __name__=='__main__':main()
