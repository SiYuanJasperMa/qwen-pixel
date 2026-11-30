"""Check one aligned and one size-mismatched existing output without generation."""
import json
from pathlib import Path
import sys
from concurrent.futures import ThreadPoolExecutor

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parents[1]))
from pixel.paper_judge import judge


def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--model',default='GPT-6.2-Sol')
    p.add_argument('--out',default=str(BASE/'runs/paper_judge_canary_v2'))
    p.add_argument('--two-image-low',action='store_true');args=p.parse_args()
    if args.two_image_low:
        from pixel.paper_judge_v3 import judge
    else:
        from pixel.paper_judge import judge
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    tasks = {r['id']: r for r in map(json.loads, (BASE/'inputs/emu_edit_test/tasks.jsonl').read_text().splitlines())}
    task = tasks['emu_test_0']
    generated = json.loads((BASE/'runs/official_qwen_benchmarks/emu_edit/Qwen-Image-2.1/cases/emu_test_0/result.json').read_text())
    candidates = [('no_op', task['image']), ('qwen_image_native', generated['image'])]
    def one(item):
        name, output = item
        result = judge(task['image'], output, task['instruction'],model=args.model)
        (out/(name+'.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2))
        print(json.dumps({'case':name,'pass':result['image_pass'],'mean':result['mean_score'],'alignment':result['alignment']}),flush=True)
        return name, result
    with ThreadPoolExecutor(max_workers=2) as pool: results = dict(pool.map(one,candidates))
    if results['no_op']['image_pass']: raise ValueError('No-op canary incorrectly passed')
    (out/'passed.json').write_text(json.dumps({'protocol':results['no_op']['judge_protocol'],
                                             'no_op_rejected':True,'size_mismatch_scored':True},indent=2))


if __name__=='__main__':main()
