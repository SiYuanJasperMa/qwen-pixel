"""Score executed fine-tuned outputs, draw the combined radar and stage it for the progress page."""
import argparse
import json
import shutil
import subprocess
import time
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen4_pixel.eval_pipeline import launch

RUNS = Path('/mnt/bn/embodied-lf3/masiyuan/qwen_pixel/benchmarks/five_suite_20261128/runs')
SFT = RUNS / 'qwen4_standard_sft_20261207'
RADAR = RUNS / 'radar_bench500_v1'
V2EN = '/mnt/bn/embodied-lf3/masiyuan/v2en_repro/.venv_known_good_sft/bin/python'
MANAGED = RUNS / 'code_releases/a04747681b1ffebe1a73df29606f0f796050dd10/benchmarks/five_suite_20261128/managed_process.py'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--code-release', required=True)
    p.add_argument('--no-launch', action='store_true')
    a = p.parse_args()
    release = Path(a.code_release)
    specs = json.loads((SFT / 'eval/specs.json').read_text())
    plan = json.loads((RUNS / 'BENCHMARK_RADAR_PLAN_20261205.json').read_text())
    names = [s['name'] for s in specs]
    plan['models'] = [m for m in plan['models'] if m not in names] + names
    plan['name'] = 'RadarBench-500-v1+finetuned'
    plan_path = RUNS / 'BENCHMARK_RADAR_PLAN_SFT_20261207.json'
    plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + '\n')
    (RADAR / 'sft_models.json').write_text(json.dumps(
        [{'name': s['name'], 'label': s['label']} for s in specs], ensure_ascii=False, indent=1) + '\n')
    report = {'at': time.time(), 'models': {}}
    tasks = [json.loads(line) for line in (RADAR / 'inputs/tasks.jsonl').read_text().splitlines() if line.strip()]
    ready = []
    for spec in specs:
        name = spec['name']
        output = RADAR / 'generation' / name
        results = [json.loads(p.read_text()) for task in tasks
                   if (p := output / 'cases' / task['id'] / 'result.json').is_file()]
        executed_count = sum(r.get('status') in {'generated', 'method_failure'} for r in results)
        executed = executed_count == len(tasks)
        scores = [p for task in tasks if (p := RADAR / 'scores' / name / (task['id'] + '.json')).is_file()]
        judged = sum(1 for s in scores if s.name.endswith('.json') and not s.name.endswith('.started.json')
                     and json.loads(s.read_text()).get('status') in {'judged', 'method_failure'})
        pending = [s for s in scores if s.name.endswith('.json') and not s.name.endswith('.started.json')
                   and json.loads(s.read_text()).get('status') == 'score_pending']
        report['models'][name] = {'executed': executed, 'executed_count': executed_count,
                                 'scored': judged, 'pending': len(pending), 'expected': len(tasks)}
        if executed_count:
            ready.append(name)
        # The single scorer archives failed attempts before retrying transport errors.
    if ready and not a.no_launch:
        # Detached processes on the developer tool sandbox do not provide durable
        # ownership. Only a scorer bound to an existing Merlin Pod owns this stage.
        lives = sorted(SFT.glob('lifecycle_eval_scorer_cpu*.json'), key=lambda p: p.stat().st_mtime)
        life = json.loads(lives[-1].read_text()) if lives else None
        if not life or life['status'] != 'running':
            argv = [V2EN, '-u', str(release / 'benchmark_radar/run.py'), '--plan', str(plan_path),
                    '--role', 'scorer', '--workers', '8', '--interval', '30']
            report['scorer'] = launch('scorer', 'cpu', argv,
                                     {'CUDA_VISIBLE_DEVICES': '', 'PYTHONDONTWRITEBYTECODE': '1',
                                      'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'},
                                     job=tuple(specs[0]['job']))
        else:
            report['scorer'] = 'running'
    radar = subprocess.run([V2EN, str(release / 'benchmark_radar/sft_radar.py'), '--plan', str(plan_path),
                            '--extras', str(RADAR / 'sft_models.json'), '--output', str(RADAR / 'site')],
                           capture_output=True, text=True, timeout=300)
    report['radar'] = {'rc': radar.returncode, 'summary': radar.stdout.strip()[-600:], 'error': radar.stderr[-300:] if radar.returncode else ''}
    if (RADAR / 'site/sft_radar.png').is_file():
        publish = RUNS / 'data_production_cpu_v6_20261207/web/publish'
        publish.mkdir(parents=True, exist_ok=True)
        shutil.copy2(RADAR / 'site/sft_radar.png', publish / 'sft-radar.png')
        shutil.copy2(RADAR / 'site/sft_radar.json', publish / 'sft-radar.json')
        report['radar']['staged'] = True
    (SFT / 'eval/finish_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=1) + '\n')
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
