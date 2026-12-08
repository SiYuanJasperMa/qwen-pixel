"""Add the matched agentic arm to the existing five-benchmark radar and live page."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time

from benchmark_radar.sft_radar import build, draw


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    agentic = json.loads(args.plan.read_text())
    root = Path(agentic['root'])
    baseline = Path(agentic['baseline_root'])
    extras = json.loads((baseline / 'sft_models.json').read_text())
    extras.append({'name': agentic['model_name'], 'label': 'GPT-6.1-Sol + agentic refine (<=3 calls)',
                   'root': str(root), 'inference_mode': 'agentic', 'protocol_id': agentic['protocol_id']})
    plan = {'root': str(baseline), 'name': 'RadarBench-500: single-call vs agentic refinement',
            'benchmarks': agentic['benchmarks'], 'models': ['GPT-6.1-Sol', 'Qwen4-35B-A3B', 'Qwen-Image-2.1'],
            'protocol_id': 'radar_official_source_only_single_completion_8192_v1'}
    summary = build(plan, extras)
    site = root / 'site'
    summary['plotted_models'] = draw(summary, plan, site)
    summary['complete_models'] = [m for m in summary['models'] if all(summary['cells'][b][m]['complete']
                                                                   for b in summary['benchmarks'])]
    summary['plot_protocol'] = 'Same 500 cases, 100 per suite; single-call baselines vs up to3 agentic calls; pending axes omitted'
    summary['per_model_protocols'] = {m: agentic['protocol_id'] if m == agentic['model_name'] else plan['protocol_id']
                                      for m in summary['models']}
    (site / 'sft_radar.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    publish = root.parent / 'data_production_cpu_v6_20261207/web/publish'
    for source, destination in [('sft_radar.png', 'sft-radar.png'), ('sft_radar.json', 'sft-radar.json')]:
        previous = publish / destination
        backup = site / ('before_agentic_' + destination)
        if previous.is_file() and not backup.exists():
            shutil.copyfile(previous, backup)
        shutil.copyfile(site / source, previous)
    if args.publish:
        from qwen4_pixel.live_panel import main as publish_page
        publish_page()
    receipt = {'at': time.time(), 'plotted_models': summary['plotted_models'],
               'agentic_complete_axes': sum(summary['cells'][b][agentic['model_name']]['complete'] for b in summary['benchmarks']),
               'artifacts': {p.name: {'bytes': p.stat().st_size, 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}
                             for p in (site / 'sft_radar.png', site / 'sft_radar.svg', site / 'sft_radar.json')}}
    (root / 'radar_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
