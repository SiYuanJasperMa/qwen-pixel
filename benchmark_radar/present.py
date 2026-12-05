"""Present exact frozen cases, outcome boundaries and paired comparisons.

This module makes no model calls and never overwrites the active scorer's files.
"""
import argparse
import base64
from collections import Counter, defaultdict
from datetime import datetime, timezone, timedelta
import hashlib
import html
import json
import math
import os
from pathlib import Path
import statistics
import time

MODELS = ['GPT-6.1-Sol', 'Qwen4-35B-A3B', 'Qwen-Image-2.1']
GRADES = ['instruction_adherence', 'preservation', 'visual_quality', 'target_extent_score']
LABELS = {'add': '添加', 'background': '背景', 'color': '调色', 'global': '全局',
          'local': '局部', 'remove': '移除', 'style': '风格', 'text': '文字',
          'action': '姿态', 'adjust': '调整', 'compose': '组合', 'extract': '提取',
          'replace': '替换', 'instruction_edit': '指令编辑',
          'background_change': '背景替换', 'color_alter': '调色',
          'material_alter': '材质', 'motion_change': '姿态', 'ps_human': '人物',
          'style_change': '风格', 'subject-add': '添加', 'subject-remove': '移除',
          'subject-replace': '替换', 'text_change': '文字', 'tone_transfer': '色调'}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes()) if path.is_file() else None


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode()
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_bytes(data)
    temporary.replace(path)


def terminal(score, generation, task, model):
    if not score or score.get('status') not in {'judged', 'method_failure'}:
        return None
    if score.get('source_sha256') != task['source_sha256'] or score.get('instruction') != task['instruction']:
        raise ValueError('Scored input identity mismatch: ' + task['id'])
    if score.get('model') != model or score.get('id', score.get('case_id')) != task['id']:
        raise ValueError('Scored model/case mismatch: ' + task['id'])
    if score['status'] == 'method_failure':
        if not generation or generation.get('status') != 'method_failure' or not generation.get('model_call_complete'):
            raise ValueError('Method failure lacks completed model evidence')
        return False
    if score.get('judge_protocol') != 'paper_gpt56sol_two_image_low_v3':
        raise ValueError('Unexpected judge protocol')
    grades = score.get('judge', {})
    if any(type(grades.get(k)) not in {int, float} or not 1 <= grades[k] <= 5 for k in GRADES):
        raise ValueError('Invalid raw judge grades')
    if type(grades.get('target_extent_complete')) is not bool:
        raise ValueError('Unverified target extent')
    passed = grades['target_extent_complete'] and all(grades[k] >= 4 for k in GRADES)
    if score.get('image_pass') is not passed:
        raise ValueError('Raw grades and frozen strict verdict disagree')
    return passed


def wilson(k, n):
    if not n:
        return None
    z = 1.959963984540054
    p = k / n
    mid = (p + z*z/(2*n)) / (1 + z*z/n)
    radius = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/(1+z*z/n)
    return [mid-radius, mid+radius]


def cell(rows, model):
    finished = [r for r in rows if r['verdict'][model] is not None]
    k = sum(r['verdict'][model] is True for r in finished)
    return {'scheduled': len(rows), 'resolved': len(finished), 'strict_successes': k,
            'generation_records': sum(r['generation'][model] is not None for r in rows),
            'produced_images': sum(bool(r['generation'][model] and r['generation'][model].get('image')) for r in rows),
            'method_failures': sum(bool(r['score'][model] and r['score'][model].get('status') == 'method_failure') for r in rows),
            'complete': len(finished) == len(rows),
            'strict_success_rate': k / len(rows) if len(finished) == len(rows) else None,
            'wilson_ci95': wilson(k, len(rows)) if len(finished) == len(rows) else None}


def compare(rows, first, second):
    if any(r['verdict'][first] is None or r['verdict'][second] is None for r in rows):
        return None
    a = sum(r['verdict'][first] and not r['verdict'][second] for r in rows)
    b = sum(r['verdict'][second] and not r['verdict'][first] for r in rows)
    n = a + b
    p = min(1., 2 * sum(math.comb(n, k) for k in range(min(a, b)+1)) / 2**n) if n else 1.
    import numpy as np
    groups = defaultdict(list)
    for r in rows:
        groups[r['task']['source_group']].append(int(r['verdict'][first])-int(r['verdict'][second]))
    ordered = [groups[k] for k in sorted(groups)]
    sizes = np.array([len(g) for g in ordered])
    totals = np.array([sum(g) for g in ordered])
    draws = np.random.default_rng(20261205).integers(0, len(ordered), size=(4000, len(ordered)))
    differences = totals[draws].sum(axis=1)/sizes[draws].sum(axis=1)
    return {'first': first, 'second': second, 'paired_cases': len(rows), 'source_clusters': len(groups),
            'first_only_success': a, 'second_only_success': b,
            'difference': (a-b)/len(rows), 'mcnemar_exact_two_sided_p': p,
            'p_value_scope': 'exploratory, unadjusted; no SOTA or confirmatory claim',
            'paired_source_cluster_bootstrap_ci95': np.quantile(differences, [.025, .975]).tolist(),
            'bootstrap_replicates': 4000, 'bootstrap_seed': 20261205}


def rgb(path, size=None):
    from PIL import Image
    import numpy as np
    with Image.open(path) as im:
        if im.mode in {'RGBA', 'LA'} or 'transparency' in im.info:
            rgba = im.convert('RGBA')
            im = Image.alpha_composite(Image.new('RGBA', rgba.size, 'white'), rgba).convert('RGB')
        else:
            im = im.convert('RGB')
        if size and im.size != size:
            im = im.resize(size, Image.Resampling.LANCZOS)
        return np.array(im)


def deterministic(rows, references, root):
    import numpy as np
    cache_path = root / 'runtime/presentation/pixel_metrics_cache.json'
    cache = read(cache_path) or {}
    per_case = {}
    for r in rows:
        t = r['task']
        if t['benchmark'] != 'MagicBrush':
            continue
        ref = references[t['id']]
        target = Path(ref['reference_image'])
        if digest(target.read_bytes()) != ref['reference_sha256']:
            raise ValueError('Reference changed')
        for m in MODELS:
            s = r['score'][m]
            if not s or s.get('status') != 'judged':
                continue
            output = Path(s['output'])
            out_hash = digest(output.read_bytes())
            if out_hash != s['output_sha256']:
                raise ValueError('Judged output changed')
            key = '|'.join([t['source_sha256'], ref['reference_sha256'], out_hash])
            if key not in cache:
                src = rgb(t['image'])
                size = (src.shape[1], src.shape[0])
                out, gt = rgb(output, size), rgb(target, size)
                error = (out.astype(np.float64)-gt.astype(np.float64))/255
                mse = float(np.mean(error*error))
                cache[key] = {'rgb_mae_0_1': float(np.abs(error).mean()),
                              'rgb_rmse_0_1': math.sqrt(mse),
                              'psnr_db': -10*math.log10(mse) if mse else None,
                              'exact_target_match': mse == 0,
                              'whole_frame_unchanged_pixel_fraction': float(np.all(out == src, axis=2).mean())}
            per_case[t['id']+'|'+m] = {**cache[key], 'strict_success': r['verdict'][m]}
    write(cache_path, cache)
    result = {'scope': 'MagicBrush 100 fixed official first-turn cases',
              'normalization': 'RGB /255; output and reference resized to source canvas with Lanczos when needed',
              'warning': 'Whole-frame unchanged fraction is descriptive, not correct-region preservation; no-op can maximize it.',
              'models': {}}
    for m in MODELS:
        selected = [v for k,v in per_case.items() if k.endswith('|'+m)]
        result['models'][m] = {'scored_output_coverage': len(selected), 'scheduled': 100,
                              'strict_success_output_coverage': sum(v['strict_success'] for v in selected)}
        for k in ['rgb_mae_0_1', 'rgb_rmse_0_1', 'psnr_db', 'whole_frame_unchanged_pixel_fraction']:
            values = [v[k] for v in selected if v[k] is not None]
            result['models'][m][k+'_mean'] = statistics.mean(values) if values else None
        correct = [v['whole_frame_unchanged_pixel_fraction'] for v in selected if v['strict_success']]
        result['models'][m]['unchanged_fraction_successful_edits_mean'] = statistics.mean(correct) if correct else None
    result['paired_common_outputs'] = {}
    for first, second in [('GPT-6.1-Sol','Qwen-Image-2.1'),('Qwen4-35B-A3B','GPT-6.1-Sol'),('Qwen4-35B-A3B','Qwen-Image-2.1')]:
        common=[r['task']['id'] for r in rows if r['task']['id']+'|'+first in per_case and r['task']['id']+'|'+second in per_case]
        both=[case for case in common if per_case[case+'|'+first]['strict_success'] and per_case[case+'|'+second]['strict_success']]
        result['paired_common_outputs'][first+' vs '+second]={'common_output_cases':len(common),'both_strict_success_cases':len(both),'models':{}}
        for model in [first,second]:
            values=[per_case[c+'|'+model] for c in common]
            result['paired_common_outputs'][first+' vs '+second]['models'][model]={
                'rgb_mae_0_1_mean':statistics.mean(v['rgb_mae_0_1'] for v in values) if values else None,
                'whole_frame_unchanged_pixel_fraction_mean':statistics.mean(v['whole_frame_unchanged_pixel_fraction'] for v in values) if values else None,
                'unchanged_fraction_both_successful_edits_mean':statistics.mean(per_case[c+'|'+model]['whole_frame_unchanged_pixel_fraction'] for c in both) if both else None}
    return result


def chart(data, site):
    os.environ['MPLCONFIGDIR'] = str(site.parent / 'runtime/presentation/matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    suites = data['benchmarks']
    angles = np.linspace(0, 2*np.pi, len(suites), endpoint=False)
    figure, ax = plt.subplots(figsize=(9,8), subplot_kw={'projection':'polar'})
    ax.set_theta_offset(np.pi/2); ax.set_theta_direction(-1)
    ax.set_xticks(angles, suites, fontsize=11)
    ax.set_ylim(0,100); ax.set_yticks([20,40,60,80,100], ['20%','40%','60%','80%','100%'])
    colors = {'GPT-6.1-Sol':'#df8b32','Qwen4-35B-A3B':'#208c82','Qwen-Image-2.1':'#7465ca'}
    for m in MODELS:
        done = [i for i,s in enumerate(suites) if data['cells'][s][m]['complete']]
        if len(done) == len(suites):
            values = [100*data['cells'][s][m]['strict_success_rate'] for s in suites]
            ax.plot(np.r_[angles,angles[0]], values+[values[0]], marker='o', lw=2, color=colors[m], label=m)
            ax.fill(np.r_[angles,angles[0]], values+[values[0]], alpha=.07, color=colors[m])
        elif done:
            values = [100*data['cells'][suites[i]][m]['strict_success_rate'] for i in done]
            ax.scatter(angles[done], values, s=55, color=colors[m], label=f'{m} ({len(done)}/5 axes, incomplete)')
        else:
            ax.plot([],[], color=colors[m], linestyle=':', label=m+' (pending)')
    ax.set_title('Single-call editing | 100 fixed official cases per benchmark', pad=28, fontsize=12)
    ax.legend(loc='upper right', bbox_to_anchor=(1.37,1.14), fontsize=9)
    figure.tight_layout()
    for ext in ['png','svg','pdf']:
        figure.savefig(site/('benchmark_radar.'+ext),dpi=210,bbox_inches='tight')
    plt.close(figure)


def display(c):
    return f"{c['strict_successes']}/{c['scheduled']} · {100*c['strict_success_rate']:.1f}%" if c['complete'] else f"待完成 · {c['resolved']}/{c['scheduled']} 已判定"


def findings(data):
    totals = {m: cell_totals(data, m) for m in MODELS}
    overall = '；'.join(m + ' ' + display(totals[m]) for m in MODELS)
    kinds = data['by_official_type']
    emu = kinds['Emu Edit']
    gedit = kinds['GEdit-Bench']
    img = kinds['ImgEdit-Bench']
    notes = [
        '本轮同题结果：' + overall + '。这是各类均衡覆盖的固定子集，不能直接作为官方全集排名。',
        'GPT 的可行方向：Emu 文字类 ' + display(emu['text']['GPT-6.1-Sol'])
        + '，调色类 ' + display(emu['color']['GPT-6.1-Sol'])
        + '；ImgEdit 风格类 ' + display(img['style']['GPT-6.1-Sol'])
        + '。这些类别值得进一步验证，仍需区分叠加、替换、区域定位与具体风格指令。',
        'Qwen4 的文字能力：Emu 文字类 ' + display(emu['text']['Qwen4-35B-A3B'])
        + '；GEdit 文字类 ' + display(gedit['text_change']['Qwen4-35B-A3B'])
        + '，该类 GPT 为 ' + display(gedit['text_change']['GPT-6.1-Sol'])
        + '，Qwen-Image 为 ' + display(gedit['text_change']['Qwen-Image-2.1'])
        + '。已观察到的文字叠加成功不能推广为已有文字替换、移除或相对位置排版能力。',
        '需要生成新内容或补全遮挡的编辑仍困难：GPT 的 Emu 移除类 '
        + display(emu['remove']['GPT-6.1-Sol']) + '，GEdit 背景替换类 '
        + display(gedit['background_change']['GPT-6.1-Sol'])
        + '。Qwen4 的同类结果分别为 ' + display(emu['remove']['Qwen4-35B-A3B'])
        + '、' + display(gedit['background_change']['Qwen4-35B-A3B'])
        + '。失败原因须结合源图、程序和输出核查，不能只由任务标签推断。',
        '论文范围仍待冻结：Emu 官方 text 全分类（当前导出534题）为候选，GEdit text_change 全分类99题作交叉验证。正式比较须使用完整指定范围和官方指标；本轮小类别优势没有 SOTA 证据。',
        '后续训练使用独立非测试源，补足文字定位、旧内容擦除与背景填补、字体和排版、区域调色及结构保持监督；继续筛选旧库存。测试图、指令和答案不进入 SFT/RL，当前训练保持暂停。',
    ]
    for note in data.get('quality_review_notes', []):
        notes.append('待人工复核：' + note['case_id'] + '。' + note.get('report_note_zh', note['observed_limitation'])
                     + ' 冻结分数保留，暂不作为精准局部编辑成功的证据。')
    return notes


def cell_totals(data, model):
    cells = [data['cells'][s][model] for s in data['benchmarks']]
    return {'scheduled': sum(c['scheduled'] for c in cells),
            'resolved': sum(c['resolved'] for c in cells),
            'strict_successes': sum(c['strict_successes'] for c in cells),
            'complete': all(c['complete'] for c in cells),
            'strict_success_rate': (sum(c['strict_successes'] for c in cells)
                                    / sum(c['scheduled'] for c in cells))
                                   if all(c['complete'] for c in cells) else None}


def examples(rows, site):
    from PIL import Image
    # Outcome-selected illustrations are explicitly separated from the frozen test cohort.
    requests = [('Emu Edit','text',True),('Emu Edit','color',True),
                ('Emu Edit','remove',False),('GEdit-Bench','background_change',False),
                ('ImgEdit-Bench','action',False)]
    result = []
    assets = site/'radar-assets'; assets.mkdir(exist_ok=True)
    for suite, kind, passed in requests:
        candidates = [r for r in rows if r['task']['benchmark']==suite and r['task']['edit_type']==kind
                      and r['verdict']['GPT-6.1-Sol'] is passed
                      and r['score']['GPT-6.1-Sol'] and r['score']['GPT-6.1-Sol'].get('status')=='judged']
        if not candidates:
            continue
        r = min(candidates, key=lambda r: digest(r['task']['id'].encode()))
        t = r['task']; item={'id':t['id'],'benchmark':suite,'edit_type':kind,'instruction':t['instruction'],'images':{}}
        sources={'Source':t['image']}
        for m in MODELS:
            gen=r['generation'][m]
            if gen and gen.get('image'):sources[m]=gen['image']
        for m,p in sources.items():
            name=digest((t['id']+'|'+m).encode())[:20]+'.jpg'
            with Image.open(p) as im:
                rgba=im.convert('RGBA'); im=Image.alpha_composite(Image.new('RGBA',rgba.size,'white'),rgba).convert('RGB')
                im.thumbnail((420,320)); im.save(assets/name,quality=87)
            item['images'][m]='radar-assets/'+name
        item['judgments']={m: {'strict_success':r['verdict'][m], 'raw_grades':r['score'][m].get('judge',{})}
                           for m in MODELS if r['score'][m] and r['score'][m].get('status')=='judged'}
        result.append(item)
    return result


def qwen4_progress(plan, tasks):
    root = Path(plan['root'])
    output = root / 'generation' / 'Qwen4-35B-A3B'
    started = saved = 0
    for task in tasks:
        case = output / 'cases' / task['id']
        started += (case / 'call_started.json').is_file()
        metadata = read(case / 'call_metadata.json')
        saved += bool((case / 'visible_answer.txt').is_file() and metadata
                      and metadata.get('finish_reason') in {'stop', 'length'})
    ready = read(output / 'model_ready.json')
    if ready and (ready.get('tasks_sha256') != plan['tasks_sha256']
                  or ready.get('scheduled') != len(tasks)):
        raise ValueError('Qwen4 readiness belongs to another cohort')
    path = plan.get('qwen4_runtime', {}).get('lifecycle')
    lifecycle = read(Path(path) if Path(path).is_absolute() else root.parent / path) if path else None
    status = lifecycle.get('status') if lifecycle else None
    if status == 'failed':
        label = 'Qwen4 进程已退出，待核查'
    elif ready:
        label = '生成完成，等待程序执行与评分' if saved == len(tasks) else 'Qwen4 推理中'
    elif status in {'starting', 'running'}:
        label = 'Qwen4 模型初始化中'
    elif plan.get('gpu_state', {}).get('current_resource'):
        label = '已找到新 GPU 资源，待启动'
    else:
        label = '等待新的空闲 8 卡资源'
    return {'model_ready': bool(ready), 'started_records': started,
            'saved_completions': saved, 'scheduled': len(tasks),
            'producer_status': status, 'stage_label': label}


def render(data, site):
    esc=html.escape
    stamp=datetime.fromtimestamp(data['updated'],timezone(timedelta(hours=8))).strftime('%Y-%m-%d %H:%M:%S CST')
    q4 = data['qwen4_generation_progress']
    q4_label = q4['stage_label'] + f" · 已保存回答 {q4['saved_completions']}/500"
    cards=''.join(f'<article><small>{esc(m)}</small><strong>{sum(data["cells"][s][m]["resolved"] for s in data["benchmarks"])}/500</strong><p>完整判定 · '+(esc(q4_label) if m=='Qwen4-35B-A3B' else '单题一次输出')+'</p></article>' for m in MODELS)
    overall=''.join('<tr><th>'+esc(s)+'</th>'+''.join('<td>'+display(data['cells'][s][m])+f'<small>产图 {data["cells"][s][m]["produced_images"]} · 方法失败 {data["cells"][s][m]["method_failures"]}</small></td>' for m in MODELS)+'</tr>' for s in data['benchmarks'])
    categories=''
    for s in data['benchmarks']:
        trs=''
        for k,models in data['by_official_type'][s].items():
            trs+='<tr><th>'+esc(LABELS.get(k,k))+'<small>'+esc(k)+'</small></th>'+''.join('<td>'+display(models[m])+'</td>' for m in MODELS)+'</tr>'
        categories+='<details'+(' open' if s=='Emu Edit' else '')+'><summary>'+esc(s)+' · 官方任务类型</summary><div class="scroll"><table><tr><th>任务</th>'+''.join('<th>'+m+'</th>' for m in MODELS)+'</tr>'+trs+'</table></div></details>'
    examples_html=''
    for e in data['examples']:
        pics=''.join('<figure><figcaption>'+esc(m)+'</figcaption><img loading="lazy" src="data:image/jpeg;base64,'+base64.b64encode((site/p).read_bytes()).decode()+'"></figure>' for m,p in e['images'].items())
        verdicts=''.join('<p><b>'+esc(m)+': '+('通过' if j['strict_success'] else '未通过')+'</b> · '+esc(str(j['raw_grades'].get('reason','')))+'</p>' for m,j in e['judgments'].items())
        examples_html+='<details><summary>'+esc(e['benchmark']+' · '+LABELS.get(e['edit_type'],e['edit_type'])+' · '+e['id'])+'</summary><p>'+esc(e['instruction'])+'</p><div class="pics">'+pics+'</div>'+verdicts+'</details>'
    pairs=''
    for s, comparisons in data['paired_comparisons'].items():
        for label,p in comparisons.items():
            if p:
                lo,hi=p['paired_source_cluster_bootstrap_ci95']
                pairs+=f'<tr><th>{esc(s)}</th><td>{esc(label)}</td><td>{100*p["difference"]:+.1f} pp</td><td>[{100*lo:+.1f}, {100*hi:+.1f}] pp</td><td>{p["mcnemar_exact_two_sided_p"]:.4g}</td></tr>'
    pixel=''
    for m,v in data['deterministic_magicbrush']['models'].items():
        fmt=lambda x:'待测' if x is None else f'{x:.4f}'
        pixel+=f'<tr><th>{m}</th><td>{v["scored_output_coverage"]}/100</td><td>{fmt(v["rgb_mae_0_1_mean"])}</td><td>{fmt(v["rgb_rmse_0_1_mean"])}</td><td>{fmt(v["psnr_db_mean"])}</td></tr>'
    body='''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Qwen Pixel · 能力边界与 Benchmark</title><style>
    :root{--bg:#0d1520;--card:#172333;--text:#e7edf4;--muted:#9caec2;--line:#2a3c52;--accent:#83c5ed}*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:15px/1.7 system-ui}main{max-width:1160px;margin:auto;padding:32px 22px 60px}h1{font-size:30px;margin:0}h2{font-size:22px;margin:32px 0 14px}p,small{color:var(--muted)}small{display:block;font-size:12px}a{color:var(--accent)}nav{display:flex;gap:20px;flex-wrap:wrap;margin:18px 0}.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:14px}article,.panel,details{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:18px}strong{display:block;font-size:32px}.notice{border-left:3px solid var(--accent);padding:12px 16px;background:var(--card);margin:18px 0}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;font-size:13px}td,th{text-align:left;padding:12px;border-bottom:1px solid var(--line)}summary{cursor:pointer;color:var(--accent)}details{margin:12px 0}.chart{background:white;border-radius:12px;text-align:center;padding:8px}.chart img{width:min(100%,860px)}.pics{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}figure{margin:0}figure img{width:100%;height:240px;object-fit:contain;background:#101a27}figcaption{font-size:12px}button{background:var(--card);color:var(--text);border:1px solid var(--line);border-radius:7px;padding:8px 14px;cursor:pointer}footer{margin-top:32px;font-size:12px;color:var(--muted)}@media(max-width:750px){.cards,.pics{grid-template-columns:1fr}main{padding:22px 14px}h1{font-size:25px}}
    </style></head><body><main><h1>Qwen Pixel：哪些编辑可以交给 LLM？</h1><p>五套公认 benchmark · GPT-6.1-Sol / Qwen4 / Qwen-Image · 同题比较</p>
    <nav><a href="#radar">总览雷达</a><a href="#types">任务分类</a><a href="#boundary">能力边界</a><a href="#examples">看图与原始判分</a><a href="history/training/index.html">历史训练与验证</a></nav>'''
    body+='<p>数据更新：'+stamp+' <button onclick="location.reload()">刷新 ↻</button></p><div class="cards">'+cards+'</div>'
    resource = data.get('gpu_state', {}).get('current_resource', {})
    resource_note = ('当前 GPU Job：' + esc(resource['job_run_id']) +
                     f" · {resource.get('actual_gpu_count', '待核验')} 卡。") if resource else ''
    body+='<div class="notice">最高优先级：多 benchmark 的 zero-shot 能力比较。SFT 暂缓，RL 暂停。'+esc(q4_label)+'。'+resource_note+'生成、程序执行和严格评分分别计数；启动记录不计为完成结果。</div>'
    svg=(site/'benchmark_radar.svg').read_text();svg=svg[svg.index('<svg'):]
    body+='<section id="radar"><h2>统一严格成功率</h2><div class="chart" style="overflow:hidden">'+svg+'</div><style>.chart svg{width:min(100%,860px);height:auto}</style><p>每套固定100题，按官方类别均衡覆盖。五轴完整的模型显示闭合曲线；未完成的轴保持待测，不填零。</p><div class="scroll"><table><tr><th>Benchmark</th>'+''.join('<th>'+m+'</th>' for m in MODELS)+'</tr>'+overall+'</table></div><p>四维均≥4/5且完整目标范围才成功。方法失败留在分母，服务/未知结果待核查。本轮为固定子集筛查；分布不同于官方全集，不能直接对照榜单宣称SOTA。</p><p><a href="benchmark_radar.svg">SVG</a> · <a href="benchmark_radar.pdf">PDF</a> · <a href="progress.json">机读结果</a> · <a href="REPORT.md">中文报告</a></p></section>'
    body+='<section id="types"><h2>按官方编辑类型拆解</h2>'+categories+'</section>'
    body+='<section id="boundary"><h2>当前证据支持什么？</h2><div class="panel">'+''.join('<p>'+esc(note)+'</p>' for note in data['findings'])+'</div></section>'
    body+='<section id="examples"><h2>原图、输出与裁判理由</h2><p>以下按指定任务类型/成功或失败展示案例，再按case ID固定hash选例。仅作说明，不参与测试抽样、筛题或分母计算。</p>'+examples_html+'</section>'
    body+='<details><summary>配对差异与不确定性</summary><div class="scroll"><table><tr><th>Benchmark</th><th>比较</th><th>成功率差</th><th>源图分组 bootstrap 95% CI</th><th>McNemar p</th></tr>'+pairs+'</table></div><p>完整同题配对；p值为探索性、未做多重比较校正。重复源图另报分组bootstrap区间，不以少数题宣称显著优势。</p></details>'
    body+='<details><summary>MagicBrush真值像素误差</summary><div class="scroll"><table><tr><th>模型</th><th>已评分产图覆盖</th><th>RGB MAE ↓</th><th>RGB RMSE ↓</th><th>PSNR ↑</th></tr>'+pixel+'</table></div><p>RGB归一化到[0,1]；在源图画布上计算。无输出题不纳入像素均值，覆盖数另列。像素误差不是语义成功率。全图相同比例仅保留为描述性统计，不能冒充正确未编辑区域的保持得分。</p></details>'
    body+='''<details><summary>协议与模型设置</summary><p>模型仅看源图与原指令。程序模型PIL/NumPy/经典OpenCV，单次completion，8192输出上限，无repair/best-of-K；GPT高reasoning，Qwen4 greedy/off，context16384。Qwen-Image固定revision、40 steps、seed42。统一裁判GPT-5.6-Sol低reasoning、2048 tokens，保留raw pass和四维分数。</p><p>PIE++包含将原生多项编辑注释转成一条编辑指令的适配层；全部模型共享同一适配指令。跨模型输入语义相同，原生预处理与推理预算各自记录。GPT系裁判偏差仍是限制，正式结论应加确定性指标和独立裁判/人工核查。</p></details>'''
    body+='<footer>RadarBench-500-v1 · '+esc(data['tasks_sha256'])+'<br>历史报告单独保留。本页只展示真实完成记录；未完成比较不会给出排名。</footer></main></body></html>'
    (site/'index.html').write_text(body)


def build(plan, output):
    root=Path(plan['root']); source=root/'inputs/tasks.jsonl'
    raw=source.read_bytes(); manifest=read(root/'inputs/manifest.json')
    if digest(raw)!=manifest['tasks_sha256']:
        raise ValueError('Frozen cohort hash mismatch')
    tasks=[json.loads(l) for l in raw.splitlines() if l.strip()]
    if len(tasks)!=500 or len({t['id'] for t in tasks})!=500:
        raise ValueError('Expected 500 unique cases')
    refs={r['id']:r for r in map(json.loads,(root/'private_references/tasks.jsonl').read_text().splitlines())}
    records=[]; hashes={}
    for t in tasks:
        generation={}; scores={}; verdict={}
        for m in MODELS:
            generation[m]=read(root/'generation'/m/'cases'/t['id']/'result.json')
            p=root/'scores'/m/(t['id']+'.json'); scores[m]=read(p)
            if p.is_file():hashes[m+'|'+t['id']]=digest(p.read_bytes())
            verdict[m]=terminal(scores[m],generation[m],t,m)
        records.append({'task':t,'generation':generation,'score':scores,'verdict':verdict})
    cells={}; kinds={}; pairs={}; dimensions={}
    for suite in plan['benchmarks']:
        rows=[r for r in records if r['task']['benchmark']==suite]
        cells[suite]={m:cell(rows,m) for m in MODELS}
        kinds[suite]={k:{m:cell([r for r in rows if r['task']['edit_type']==k],m) for m in MODELS}
                      for k in sorted({r['task']['edit_type'] for r in rows})}
        pairs[suite]={first+' vs '+second:compare(rows,first,second)
                      for first,second in [('GPT-6.1-Sol','Qwen-Image-2.1'),('Qwen4-35B-A3B','GPT-6.1-Sol'),('Qwen4-35B-A3B','Qwen-Image-2.1')]}
        dimensions[suite]={}
        for m in MODELS:
            judged=[r['score'][m]['judge'] for r in rows if r['score'][m] and r['score'][m].get('status')=='judged']
            dimensions[suite][m]={'judged_outputs':len(judged),
                'grades_below_4':{k:sum(j[k]<4 for j in judged) for k in GRADES},
                'incomplete_target_extent':sum(not j['target_extent_complete'] for j in judged)}
    output.mkdir(parents=True,exist_ok=True)
    data={'updated':time.time(),'name':plan['name'],'tasks_sha256':digest(raw),'cases':500,
          'models':MODELS,'benchmarks':plan['benchmarks'],'cells':cells,'by_official_type':kinds,
          'paired_comparisons':pairs,'dimension_failures':dimensions,
          'complete':all(cells[s][m]['complete'] for s in cells for m in MODELS),
          'protocol_id':plan['protocol_id'],'purpose':'balanced diagnostic screening; not official full-test SOTA',
          'code_provenance':plan.get('component_code_commits',{'active_generation_and_scorer':plan['code_commit']}),
          'gpu_state':plan.get('gpu_state',{}),'rl_paused':True,'sft_paused':True,
          'qwen4_generation_progress':qwen4_progress(plan,tasks),
          'deterministic_magicbrush':deterministic(records,refs,root)}
    if data['complete']:
        data['qwen4_generation_progress']['stage_label'] = 'Qwen4 500题评测已完成'
    data['quality_review_notes'] = [note for note in plan.get('case_observations', [])
                                   if note.get('raw_score_preserved') and note.get('observed_limitation')]
    data['findings'] = findings(data)
    data['examples']=examples(records,output)
    chart(data,output); render(data,output)
    lines=['# Qwen Pixel：多 benchmark 能力边界','',
           '固定500个官方测试样本；五套各100题，按官方类型均衡抽样。单次输出，统一严格评分。本轮为诊断筛查，不能直接宣称SOTA。','',
           '| Benchmark | GPT-6.1-Sol | Qwen4 | Qwen-Image-2.1 |','|---|---|---|---|']
    for s in plan['benchmarks']:lines.append('| '+s+' | '+' | '.join(display(cells[s][m]) for m in MODELS)+' |')
    q4_recorded=sum(cells[s]['Qwen4-35B-A3B']['generation_records'] for s in cells)
    lines+=['','## 能力边界',''] + data['findings'] + [
            '',data['qwen4_generation_progress']['stage_label']+f"；已保存回答{data['qwen4_generation_progress']['saved_completions']}/500，程序执行记录{q4_recorded}/500，完整判定以表格为准。SFT暂缓，RL暂停。",
            '','## 官方任务类型','']
    for s in plan['benchmarks']:
        lines+=['### '+s,'','| 官方类型 | GPT | Qwen4 | Qwen-Image |','|---|---|---|---|']
        lines+=['| '+k+' | '+' | '.join(display(c[m]) for m in MODELS)+' |' for k,c in kinds[s].items()]
        lines.append('')
    lines+=['## 配对统计','', '| Benchmark | 比较 | 差值(pp) | 源图分组95%CI(pp) | McNemar p |', '|---|---|---|---|---|']
    for s,items in pairs.items():
        for label,v in items.items():
            if v:
                lo,hi=v['paired_source_cluster_bootstrap_ci95']
                lines.append(f'| {s} | {label} | {100*v["difference"]:+.1f} | [{100*lo:+.1f}, {100*hi:+.1f}] | {v["mcnemar_exact_two_sided_p"]:.6g} |')
    lines+=['','## 收敛建议','',
            '候选主范围为Emu官方text完整测试分类（当前导出534题）；GEdit的text_change分类99题作交叉验证。正式范围尚待冻结，所有该类型题必须纳入，不按答对筛选。正式SOTA比较使用官方指标、完整范围和可访问的强基线。',
            '','训练数据以独立源图构造文字/数字替换、局部调色和结构保持监督，按同类任务筛选旧库存，执行验证与源图依赖检查保留。测试图、指令和答案不进入SFT/RL。',
            '','## 统计与限制','',
            '完整同题结果报告探索性McNemar p及源图分组bootstrap 95% CI；小类别不据此宣称优胜。GPT系裁判偏差尚需独立裁判/人工核验。',
            '','MagicBrush RGB MAE、RMSE、PSNR已按真值计算，产图覆盖数另列。像素指标不等同语义成功；全图相同像素比例不能证明正确未编辑区域保持。',
            '',f"冻结输入SHA-256：`{digest(raw)}`",'']
    (output/'REPORT.md').write_text('\n'.join(lines))
    write(output/'progress.json',data)
    receipt={'created_at':time.time(),'score_file_sha256':hashes,'tasks_sha256':digest(raw),
             'files':{p.name:{'bytes':p.stat().st_size,'sha256':digest(p.read_bytes())}
                      for p in output.iterdir() if p.is_file()}}
    write(root/'runtime/presentation/build_receipt.json',receipt)
    return data


def main():
    p=argparse.ArgumentParser();p.add_argument('--plan',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args(); data=build(read(args.plan),args.output)
    print(json.dumps({'complete':data['complete'],'resolved':{m:sum(data['cells'][s][m]['resolved'] for s in data['benchmarks']) for m in MODELS},'output':str(args.output)}))


if __name__=='__main__':main()
