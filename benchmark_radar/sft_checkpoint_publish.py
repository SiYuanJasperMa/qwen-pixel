"""Export all completed SFT checkpoint results from the owning outcome report."""
import hashlib
from html import escape
import json
from pathlib import Path
import time

RUNS = Path('/mnt/bn/embodied-lf3/masiyuan/qwen_pixel/benchmarks/five_suite_20261128/runs')
OUT = RUNS / 'data_production_cpu_v6_20261207/web/publish'


def main():
    source = RUNS / 'qwen4_standard_sft_20261207/eval/training_outcome_final.json'
    outcome = json.loads(source.read_text())
    baseline = RUNS / 'radar_bench500_v1'
    inventory = json.loads((baseline / 'sft_models.json').read_text())
    current_path = OUT / 'sft-evaluation.json'
    previous_commit = json.loads((OUT.parent / 'publish_receipt.json').read_text())['commit']
    current = {row['name']:row for row in json.loads(current_path.read_text())['runs']}
    arm_root = RUNS / 'qwen4_agentic_refine3_20261209/sft4500'
    plan = json.loads((arm_root / 'plan.json').read_text())
    agentic = json.loads((arm_root / 'summary.json').read_text())
    tasks_hash = hashlib.sha256((baseline / 'inputs/tasks.jsonl').read_bytes()).hexdigest()
    assert tasks_hash == outcome['tasks_sha256'] == plan['tasks_sha256']
    assert agentic['all_complete'] and agentic['completed_pairs'] == 500
    rows = []
    for item in inventory:
        name = item['name']
        value = outcome['metrics'][name]
        observed = current[name]
        assert value['resolved'] == observed['resolved'] == 500
        assert value['strict_successes'] == observed['strict_successes']
        assert sum(cell['successes'] for cell in value['by_benchmark'].values()) == value['strict_successes']
        assert all(value['by_benchmark'][suite]['cases'] == 100 for suite in plan['benchmarks'])
        rows.append({'model':name, 'label':item['label'], 'mode':'single-call', 'resolved':500,
                     'strict_successes':value['strict_successes'], 'strict_rate':value['rate'],
                     'produced_images':observed['produced_images'], 'by_benchmark':value['by_benchmark']})
    original = outcome['metrics'][plan['baseline_model']]
    assert original['strict_successes'] == agentic['paired']['baseline_successes']
    assert all(original['by_benchmark'][suite]['successes'] == agentic['suites'][suite]['baseline_successes']
               for suite in plan['benchmarks'])
    rows.append({'model':plan['model_name'], 'label':plan['baseline_model'] + ' + agentic', 'mode':'agentic <=3 calls',
                 'resolved':500, 'strict_successes':agentic['paired']['agentic_successes'],
                 'strict_rate':agentic['paired']['agentic_successes']/500,
                 'produced_images':sum(value['produced_images'] for value in agentic['suites'].values()),
                 'by_benchmark':{suite:{'cases':100,'successes':agentic['suites'][suite]['agentic_successes']}
                                 for suite in plan['benchmarks']}, 'paired':agentic['paired']})
    data = {'updated_at':time.time(), 'cases':500, 'benchmarks':plan['benchmarks'], 'tasks_sha256':tasks_hash,
            'single_call_checkpoints':len(inventory), 'rows':rows, 'all_resolved':True,
            'threshold':outcome['threshold'], 'predeclared_final_checkpoint':outcome['primary'],
            'reference_models':{name:outcome['metrics'][name] for name in ['GPT-6.1-Sol','Qwen4-35B-A3B','Qwen-Image-2.1']},
            'source_sha256':{source.name:hashlib.sha256(source.read_bytes()).hexdigest(),
                             current_path.name+'@'+previous_commit:hashlib.sha256(current_path.read_bytes()).hexdigest(),
                             'agentic_summary.json':hashlib.sha256((arm_root/'summary.json').read_bytes()).hexdigest()},
            'verification_snapshot_commit':previous_commit,
            'base_agentic':'stopped_by_user_after_5_case_canary; excluded from official results'}
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'sft-checkpoints.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    body = []
    for row in rows:
        cells = ''.join(f'<td>{row["by_benchmark"][suite]["successes"]}%</td>' for suite in plan['benchmarks'])
        body.append('<tr><td>'+escape(row['model'])+'</td><td>'+escape(row['mode'])+'</td>'
                    f'<td>500/500</td><td>{row["produced_images"]}/500</td>'
                    f'<td><b>{row["strict_successes"]}/500 ({100*row["strict_rate"]:.1f}%)</b></td>'+cells+'</tr>')
    paired = agentic['paired']
    head = ''.join('<th>'+escape(suite)+'</th>' for suite in plan['benchmarks'])
    html = ('<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>Qwen4 SFT 完整 checkpoint 结果</title><style>body{margin:30px auto;max-width:1500px;padding:0 20px;'
            'font-family:system-ui;background:#f5f7fb;color:#172033}a{color:#1769c2}table{width:100%;border-collapse:collapse;'
            'background:white;font-size:14px}td,th{padding:12px;text-align:left;border-bottom:1px solid #dce3ee;white-space:nowrap}'
            'th{background:#edf2f9}.scroll{overflow:auto}p{line-height:1.7}</style></head><body>'
            '<p><a href="index.html#qwen-agentic">返回进度页 / 多边形图</a> · '
            '<a href="index.html#sft-training">训练和 loss 曲线</a> · <a href="sft-checkpoints.json">下载 JSON</a></p>'
            '<h1>Qwen4 SFT：全部已完成的 checkpoint 评测</h1>'
            f'<p>{len(inventory)} 个单次 checkpoint，加 1 组 agentic 对照；每组均完成同一500题。'
            '五套benchmark各100题，严格成功要求四维均≥4/5且目标区域完整。不同调用预算单独标注。</p>'
            f'<p><b>r128-step4500：单次 {paired["baseline_successes"]}/500（7.2%）→ agentic '
            f'{paired["agentic_successes"]}/500（8.4%），{paired["delta_pp"]:+.1f} pp；'
            f'新增成功 {paired["gained"]}、回退 {paired["lost"]}，配对 McNemar p={paired["exact_mcnemar_p"]:.3f}。</b></p>'
            '<p>底座 agentic 已按用户要求停止，只完成5题试运行，不计正式成绩。本轮8卡推理已结束。</p>'
            '<div class="scroll"><table><thead><tr><th>模型 / checkpoint</th><th>调用方式</th><th>已评</th>'
            '<th>有效产图</th><th>总体严格成功</th>'+head+'</tr></thead><tbody>'+''.join(body)+'</tbody></table></div>'
            '<p>这是一组固定500题对照；不代表官方完整benchmark track。原始checkpoint、回复、输出和评分继续保留。</p></body></html>')
    (OUT/'sft-checkpoints.html').write_text(html)
    assert len(rows) == len(inventory)+1 and all(row['resolved']==500 for row in rows)
    print(json.dumps({'single_call_checkpoints':len(inventory),'agentic_arms':1,'rows':len(rows),'all_resolved':True,
                      'files':{name:{'bytes':(OUT/name).stat().st_size,'sha256':hashlib.sha256((OUT/name).read_bytes()).hexdigest()}
                               for name in ['sft-checkpoints.html','sft-checkpoints.json']}},indent=2))


if __name__=='__main__':
    main()
