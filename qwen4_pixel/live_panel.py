"""Refresh the data-production panel and the combined SFT loss chart on the static page, then read back."""
import base64
import datetime
import glob
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from html import escape

os.environ.setdefault('HF_HOME', str(Path(__file__).resolve().parent / 'runtime' / 'hf'))
os.environ.setdefault('HF_HUB_DISABLE_XET', '1')

import requests
from huggingface_hub import HfApi

RUNS = Path('/mnt/bn/embodied-lf3/masiyuan/qwen_pixel/benchmarks/five_suite_20261128/runs')
BASE = RUNS / 'data_production_cpu_v6_20261207'
SFT = RUNS / 'qwen4_standard_sft_20261207'
REPO = 'HuggingFriends/qwen-pixel-live'
PUBLIC = 'https://huggingfriends-qwen-pixel-live.static.hf.space'
TOTAL_STEPS = 2515
RUN_SPECS = [('lora_full_v1', 'LoRA 秩 16 · H20×8', '#83c5ed'),
             ('lora_r64_full_v1', 'LoRA 秩 64 · A800×8', '#f4a261')]
SMOOTH_WINDOW = 100
sys.path.insert(0, str(RUNS / 'code_releases/75d766b324cd4c8cde4b95b77f41ac4f3b65238c'))
from benchmark_radar.publish import html_payload  # noqa: E402

TRAINING_JS = r"""
<script>(()=>{const W=760,H=300,L=48,R=14,T=34,B=32;
function draw(d){const s=document.getElementById('sft-loss-svg');if(!s)return;const runs=d.runs||[];if(!runs.some(r=>r.points&&r.points.length)){s.innerHTML='<text x="10" y="20" fill="#9caec2" font-size="13">还没有训练步记录</text>';return;}
let lo=Infinity,hi=-Infinity;for(const r of runs){for(const p of (r.points||[])){lo=Math.min(lo,p[1]);hi=Math.max(hi,p[1]);}for(const m of (r.moving_average||[])){lo=Math.min(lo,m[1]);hi=Math.max(hi,m[1]);}}
lo=Math.floor(lo*20)/20;hi=Math.ceil(hi*20)/20;const span=(hi-lo)||0.1;const x=v=>L+(W-L-R)*v/d.total_steps,y=v=>T+(H-T-B)*(1-(v-lo)/span);
let out='';for(let g=0;g<=4;g++){const v=lo+span*g/4,yy=y(v);out+=`<line x1="${L}" x2="${W-R}" y1="${yy}" y2="${yy}" stroke="#2a3c52" stroke-width="1"/><text x="${L-6}" y="${yy+4}" fill="#9caec2" font-size="11" text-anchor="end">${v.toFixed(2)}</text>`;}
for(let g=0;g<=5;g++){const st=d.total_steps*g/5,xx=x(st);out+=`<text x="${xx}" y="${H-8}" fill="#9caec2" font-size="11" text-anchor="middle">${Math.round(st)}</text>`;}
out+=`<text x="${(L+W-R)/2}" y="${H-0}" fill="#9caec2" font-size="11" text-anchor="middle"> </text>`;
runs.forEach((r,i)=>{const pts=r.points||[],ma=r.moving_average||[];const lx=L+i*190;
out+=`<line x1="${lx}" x2="${lx+22}" y1="${T-16}" y2="${T-16}" stroke="${r.color}" stroke-width="3"/><text x="${lx+28}" y="${T-12}" fill="#e7edf4" font-size="12">${r.label}</text>`;
if(pts.length>1)out+='<polyline fill="none" stroke="'+r.color+'" stroke-width="0.8" opacity="0.22" points="'+pts.map(p=>x(p[0]).toFixed(1)+','+y(p[1]).toFixed(1)).join(' ')+'"/>';
if(ma.length>1)out+='<polyline fill="none" stroke="'+r.color+'" stroke-width="2.6" points="'+ma.map(p=>x(p[0]).toFixed(1)+','+y(p[1]).toFixed(1)).join(' ')+'"/>';
const last=ma[ma.length-1]||pts[pts.length-1];if(last)out+=`<circle cx="${x(last[0])}" cy="${y(last[1])}" r="4" fill="${r.color}"/>`;});
s.innerHTML=out;}
function fill(d){(d.runs||[]).forEach(r=>{const set=(id,v)=>{const e=document.getElementById(r.key+'-'+id);if(e)e.textContent=v;};set('step',r.step.toLocaleString()+' / '+(r.total_steps||d.total_steps).toLocaleString());set('loss',r.step?r.latest_loss.toFixed(4):'待首步');set('mean',r.step?r.mean_last10.toFixed(4):'待首步');set('smooth',r.mean_last100===null?'待积累':r.mean_last100.toFixed(4));set('trend',r.last100_delta===null?'待积累':(r.last100_delta>0?'+':'')+r.last100_delta.toFixed(4));set('speed',r.step?r.seconds_per_step.toFixed(2):'待首步');set('eta',r.remaining);set('ckpt',r.checkpoints.length?r.checkpoints.map(c=>c.toLocaleString()).join(', '):'尚未保存');set('state',r.state_label||r.state);});const u=document.getElementById('sft-updated');if(u)u.textContent=d.updated_cst;draw(d);}
const embedded=document.getElementById('sft-training-data');if(embedded){try{fill(JSON.parse(embedded.textContent));}catch(e){}}
const b=document.getElementById('sft-refresh');if(b)b.onclick=async()=>{b.disabled=true;try{const r=await fetch('sft-training.json?ts='+Date.now());if(!r.ok)throw Error('读取失败');fill(await r.json());}catch(e){b.textContent='读取失败，点击重试';}finally{b.disabled=false;}};})();</script>"""


def run_state(key, label, color, total_steps=2515):
    state = {'key': key, 'label': label, 'color': color, 'points': [], 'moving_average': [], 'step': 0,
             'latest_loss': None, 'mean_last10': None, 'mean_first10': None, 'seconds_per_step': 0.0,
             'remaining': '未知', 'checkpoints': [], 'state': 'unknown', 'total_steps': total_steps,
             'mean_last100': None, 'mean_previous100': None, 'last100_delta': None}
    run_root = SFT / 'runs'
    if key == 'lora_r128_e2':
        plan = SFT / 'main_experiment_plan.json'
        if plan.exists():
            run_root = Path(json.loads(plan.read_text()).get('runs_directory', run_root))
        workflow = SFT / 'main_workflow_status.json'
        if workflow.exists():
            progress = json.loads(workflow.read_text())
            state['state'] = progress['state']
            state['remaining'] = '待当前评测结束' if progress['state'] == 'waiting_for_baseline_evaluation' else '待实测'
    life = SFT / f'lifecycle_{key}.json'
    if life.exists():
        state['state'] = json.loads(life.read_text())['status']
    runs = sorted(glob.glob(str(run_root / f'{key}/v*')))
    if runs:
        run = runs[-1]
        log = Path(run) / 'logging.jsonl'
        rows = [json.loads(l) for l in log.read_text().splitlines() if l.strip()] if log.is_file() else []
        pts = [(int(r['global_step/max_steps'].split('/')[0]), float(r['loss'])) for r in rows
               if isinstance(r, dict) and 'loss' in r]
        if pts:
            state['points'] = pts
            state['moving_average'] = [[s, round(sum(v for _, v in pts[max(0, i - SMOOTH_WINDOW + 1):i + 1]) / len(pts[max(0, i - SMOOTH_WINDOW + 1):i + 1]), 4)]
                                       for i, (s, _) in enumerate(pts) if i >= 4]
            state.update(step=pts[-1][0], latest_loss=pts[-1][1],
                         mean_last10=sum(v for _, v in pts[-10:]) / len(pts[-10:]),
                         mean_first10=sum(v for _, v in pts[:10]) / len(pts[:10]))
            if len(pts) >= 100:
                state['mean_last100'] = sum(v for _, v in pts[-100:]) / 100
            if len(pts) >= 200:
                state['mean_previous100'] = sum(v for _, v in pts[-200:-100]) / 100
                state['last100_delta'] = state['mean_last100'] - state['mean_previous100']
            last = [r for r in rows if isinstance(r, dict) and 'train_speed(s/it)' in r]
            if last:
                try:
                    state['seconds_per_step'] = float(last[-1]['train_speed(s/it)'])
                except (TypeError, ValueError):
                    pass
                state['remaining'] = str(last[-1].get('remaining_time', '未知'))
            if key == 'lora_r128_e2' and state['step'] < total_steps:
                # Swift's cumulative average includes the several-minute first-step
                # warmup. Estimate from recent elapsed-time differences instead.
                samples = [r for r in rows if isinstance(r, dict) and 'loss' in r and 'elapsed_time' in r]
                if len(samples) < 10:
                    state['seconds_per_step'] = 0.0
                    state['remaining'] = '积累稳定步速中'
                else:
                    def seconds(text):
                        return sum(float(value) * {'d': 86400, 'h': 3600, 'm': 60, 's': 1}[unit]
                                   for value, unit in re.findall(r'(\d+(?:\.\d+)?)\s*([dhms])', text))
                    recent = samples[max(1, len(samples) - 50):]
                    first, final = recent[0], recent[-1]
                    steps = int(final['global_step/max_steps'].split('/')[0]) - int(first['global_step/max_steps'].split('/')[0])
                    speed = (seconds(final['elapsed_time']) - seconds(first['elapsed_time'])) / steps
                    if speed > 0:
                        state['seconds_per_step'] = speed
                        remaining = int((total_steps - state['step']) * speed)
                        state['remaining'] = f'约 {remaining // 3600} 小时 {(remaining % 3600) // 60} 分钟'
        state['checkpoints'] = sorted(int(d.split('-')[1]) for d in os.listdir(run) if d.startswith('checkpoint-'))
    state['state_label'] = {'main_running': '训练中', 'main_complete': '训练完成',
        'main_launch_requested': '启动中', 'resume_running': '恢复验证中',
        'resume_launch_requested': '恢复验证启动中', 'resume_failed': '恢复验证失败，处理中',
        'probe_running': '训练验证中', 'probe_failed': '训练验证失败，处理中',
        'complete': '已完成', 'running': '训练中'}.get(state['state'], state['state'])
    return state


def training_section(d):
    data = json.dumps(d, ensure_ascii=False).replace('</', '<\\/')
    cards = ''
    for r in d['runs']:
        ckpt = ', '.join(str(c) for c in r['checkpoints']) or '尚未保存'
        cards += (
            f'<h3 style="margin:14px 0 8px;color:{r["color"]}">{r["label"]}</h3>'
            '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:12px">'
            f'<article><small>训练步数</small><strong id="{r["key"]}-step" style="font-size:25px">{r["step"]} / {r["total_steps"]}</strong>'
            f'<small>当前状态：<span id="{r["key"]}-state">{r["state_label"]}</span></small></article>'
            f'<article><small>最新 loss</small><strong id="{r["key"]}-loss" style="font-size:25px">{format(r["latest_loss"], ".4f") if r["step"] else "待首步"}</strong><small>单步 loss 会随样本波动</small></article>'
            f'<article><small>最近 10 步平均 loss</small><strong id="{r["key"]}-mean" style="font-size:25px">{format(r["mean_last10"], ".4f") if r["step"] else "待首步"}</strong>'
            f'<small>前 10 步平均 {format(r["mean_first10"], ".4f") if r["step"] else "待首步"}</small></article>'
            f'<article><small>最近 100 步平均 loss</small><strong id="{r["key"]}-smooth" style="font-size:25px">{format(r["mean_last100"], ".4f") if r["mean_last100"] is not None else "待积累"}</strong>'
            f'<small>较前 100 步变化 <span id="{r["key"]}-trend">{format(r["last100_delta"], "+.4f") if r["last100_delta"] is not None else "待积累"}</span></small></article>'
            f'<article><small>速度</small><strong id="{r["key"]}-speed" style="font-size:25px">{format(r["seconds_per_step"], ".2f") if r["step"] else "待首步"}</strong><small>秒 / 步</small></article>'
            f'<article><small>预计剩余</small><strong id="{r["key"]}-eta" style="font-size:19px">{r["remaining"]}</strong><small>按当前速度估算</small></article>'
            f'<article><small>已保存 checkpoint</small><strong id="{r["key"]}-ckpt" style="font-size:19px">{ckpt}</strong><small>{"每 500 步及 epoch 末保存" if r["key"] == "lora_r128_e2" else "历史对照 checkpoint 保留"}</small></article>'
            '</div>')
    return (
        '<section id="sft-training" style="border:1px solid var(--line);border-radius:14px;background:var(--card);padding:20px;margin:24px 0">'
        '<h2 style="margin:0 0 6px">Qwen4 SFT 训练与对照（ms-swift / FSDP2）</h2>'
        '<p style="margin:0 0 12px">秩 16、64 的一轮对照保留；下一轮主实验为秩 128、两轮，使用同一份 20,120 行冻结训练集。'
        f'数据快照：<span id="sft-updated">{d["updated_cst"]}</span> <button id="sft-refresh" type="button">刷新训练数据</button></p>'
        '<svg id="sft-loss-svg" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 300" width="100%" '
        'style="max-width:760px;display:block;margin:6px auto 0" role="img" aria-label="两组 LoRA 训练 loss 曲线"></svg>'
        '<p style="margin:6px 0 0"><small>横轴为训练步数；粗线为 100 步滑动平均，淡色细线为原始 loss；每组分母按实际计划步数显示。</small></p>'
        + cards +
        f'<script type="application/json" id="sft-training-data">{data}</script>{TRAINING_JS}</section>'
    )


def evaluation_panel():
    path = SFT / 'eval/specs.json'
    if not path.is_file():
        return '', None
    tasks = [json.loads(line) for line in (RUNS / 'radar_bench500_v1/inputs/tasks.jsonl').read_text().splitlines() if line.strip()]
    case_ids = {task['id'] for task in tasks}
    rows = []
    for spec in json.loads(path.read_text()):
        output = RUNS / 'radar_bench500_v1/generation' / spec['name']
        generated = sum((output / 'cases' / case / 'call_metadata.json').is_file()
                        and (output / 'cases' / case / 'visible_answer.txt').is_file()
                        and not (output / 'cases' / case / 'input_mismatch.json').exists() for case in case_ids)
        scores = [json.loads(p.read_text()) for case in case_ids
                  if (p := RUNS / 'radar_bench500_v1/scores' / spec['name'] / (case + '.json')).is_file()]
        judged = sum(s.get('status') == 'judged' for s in scores)
        method_failures = sum(s.get('status') == 'method_failure' for s in scores)
        resolved = judged + method_failures
        pending = sum(s.get('status') == 'score_pending' for s in scores)
        success = sum(s.get('status') == 'judged' and s.get('image_pass') is True for s in scores)
        results = [json.loads(p.read_text()) for case in case_ids
                   if (p := output / 'cases' / case / 'result.json').is_file()]
        executed = sum(r.get('status') in {'generated', 'method_failure'} for r in results)
        images = sum(r.get('status') == 'generated' and bool(r.get('image')) for r in results)
        lives = sorted(SFT.glob('lifecycle_eval_' + spec['tag'] + '_generate_v*.json'))
        life = json.loads(lives[-1].read_text()) if lives else {}
        merge_lives = sorted(SFT.glob('lifecycle_eval_' + spec['tag'] + '_merge_v*.json'),
                             key=lambda p: p.stat().st_mtime)
        merge_life = json.loads(merge_lives[-1].read_text()) if merge_lives else {}
        marker = output / 'generation_exit.json'
        done = json.loads(marker.read_text()) if marker.is_file() else {}
        generation_summary_file = output / 'generation_summary.json'
        generation_summary = json.loads(generation_summary_file.read_text()) if generation_summary_file.is_file() else {}
        generation_seconds = generation_summary.get('elapsed_seconds') if generated == len(case_ids) else None
        if resolved == len(case_ids):
            stage = '评测完成'
        elif executed:
            stage = '流水式生成、执行、评分' if generated < len(case_ids) else '生成完成，执行与评分中'
        elif done.get('exit_code') == 0 and done.get('stage') == 'execute':
            stage = '程序执行完成'
        elif done.get('exit_code') == 0 and done.get('stage') == 'generate':
            stage = '答案生成完成，待执行'
        elif life.get('status') == 'failed':
            stage = '生成失败，待处理'
        elif life.get('status') in ('starting', 'running'):
            stage = '生成答案' if (output / 'model_ready.json').is_file() else '引擎初始化'
        elif merge_life.get('status') == 'failed':
            stage = '权重准备失败，待处理'
        elif merge_life.get('status') in ('starting', 'running'):
            stage = ('合并权重中' if (SFT / spec['adapter'] / 'export_receipt.json').is_file()
                     else '导出 checkpoint 中')
        elif merge_life.get('status') == 'complete' and merge_life.get('exit_code') == 0:
            stage = '权重准备完成，待推理'
        else:
            stage = '尚未启动'
        rows.append({'name': spec['name'], 'label': spec.get('label', spec['name']),
                     'job_run_id': spec.get('job', [None])[0], 'generated': generated,
                     'scheduled': len(case_ids), 'executed': executed, 'produced_images': images,
                     'judged': judged, 'method_failures': method_failures, 'resolved': resolved,
                     'score_pending': pending, 'strict_successes': success,
                     'strict_success_rate': success / len(case_ids) if resolved == len(case_ids) else None,
                     'generation_seconds': generation_seconds,
                     'stage': stage})
    data = {'observed_at': time.time(), 'runs': rows}
    body = ''.join('<tr><td>' + escape(row['label']) + '</td><td>' + str(row['generated']) + ' / ' + str(row['scheduled'])
                   + '</td><td>' + (f'{row["generation_seconds"] / 60:.1f} 分钟' if row['generation_seconds'] is not None else '待生成完成')
                   + '</td><td>' + str(row['executed']) + ' / ' + str(row['scheduled'])
                   + '</td><td>' + str(row['judged']) + '</td><td>' + str(row['method_failures'])
                   + '</td><td>' + str(row['score_pending']) + '</td><td>' + str(row['strict_successes'])
                   + ('（' + f'{100 * row["strict_success_rate"]:.1f}%' + '）' if row['strict_success_rate'] is not None else '（评测未完成）')
                   + '</td><td>' + escape(row['stage']) + '</td></tr>' for row in rows)
    section = ('<section id="checkpoint-evaluation" style="border:1px solid var(--line);border-radius:14px;background:var(--card);padding:20px;margin:24px 0">'
               '<h2 style="margin:0 0 8px">Qwen4 checkpoint 评测进度</h2>'
               '<p>使用已有 H20×8 和 A800×8 节点与 vLLM，测试相同的 500 个固定样本。答案落盘后立即并发执行、评分。程序失败计入已解决样本；服务错误保持待评分。每套 100 题评分完整后显示对应轴，五套全部完成后闭合多边形。</p>'
               '<div style="overflow-x:auto"><table><thead><tr><th>模型</th><th>答案生成</th><th>生成耗时（不含初始化）</th><th>程序执行</th><th>图像已评分</th><th>程序失败</th><th>评分待重试</th><th>严格成功</th><th>当前阶段</th></tr></thead><tbody>' + body + '</tbody></table></div></section>')
    return section, data


def performance_panel():
    rows = []
    for hardware, suffix in [('H20×8', ''), ('A800×8', '_a800')]:
        for continuous, variant in [(False, ''), (True, '_continuous')]:
            status_file = SFT / ('performance_workflow_status' + variant + suffix + '.json')
            if not status_file.exists():
                continue
            status = json.loads(status_file.read_text())
            root = SFT / ('eval/performance_graph_r64' + variant + suffix) / 'generation'
            summary_file = root / 'generation_summary.json'
            summary = json.loads(summary_file.read_text()) if summary_file.exists() else {}
            lives = sorted(SFT.glob('lifecycle_eval_performance_r64_graph' + variant + suffix + '_generate*.json'),
                           key=lambda p: p.stat().st_mtime)
            life = json.loads(lives[-1].read_text()) if lives else {}
            ready_file = root / 'model_ready.json'
            ready = json.loads(ready_file.read_text()) if ready_file.exists() else {}
            complete = status.get('state') == 'complete'
            rows.append({'hardware': hardware, 'mode': '图模式 + 连续排队' if continuous else '图模式 + 固定批次',
                         'state': '已完成' if complete else ('诊断测试失败，修复中' if life.get('status') == 'failed'
                                                          else '生成中' if ready else '初始化中'),
                         'recorded': summary.get('recorded', 0), 'expected': 64,
                         'tokens_per_second': status.get('output_tokens_per_second') if complete else None,
                         'generation_seconds': status.get('elapsed_seconds') if complete else None,
                         'initialization_seconds': ready['ready_at'] - life['started_at'] if ready and life else None,
                         'first_result_seconds': summary.get('first_result_seconds'),
                         'elapsed_speedup': status.get('elapsed_speedup'),
                         'identical_outputs': status.get('identical_outputs')})
    if not rows:
        return '', None
    def number(value):
        return '—' if value is None else f'{value:.1f}'
    body = ''.join('<tr><td>' + r['hardware'] + '</td><td>' + r['mode'] + '</td><td>'
                   + str(r['recorded']) + '/64 · ' + r['state'] + '</td><td>'
                   + number(r['tokens_per_second']) + '</td><td>' + number(r['initialization_seconds'])
                   + '</td><td>' + number(r['generation_seconds']) + '</td></tr>' for r in rows)
    section = ('<section id="inference-performance" style="border:1px solid var(--line);border-radius:14px;background:var(--card);padding:20px;margin:24px 0">'
               '<h2 style="margin:0 0 8px">Checkpoint 推理速度</h2>'
               '<p>同一组 64 个训练输入用于速度测试，不计入 benchmark 成绩。保持单次回答、8192 输出 token、16384 上下文和 32 并发上限。冷启动和生成分别计时；连续排队每题完成就保存。未结束的测试不报最终吞吐。</p>'
               '<div style="overflow-x:auto"><table><tr><th>资源</th><th>模式</th><th>进度</th><th>输出 token/s</th><th>冷启动秒</th><th>生成秒</th></tr>'
               + body + '</table></div></section>')
    return section, {'observed_at': time.time(), 'runs': rows}


def outcome_panel():
    path = SFT / 'eval/training_outcome_final.json'
    if not path.is_file():
        return '', None
    data = json.loads(path.read_text())
    plan = json.loads((SFT / 'main_experiment_plan.json').read_text())
    if (data['cases'] != 500 or data['tasks_sha256'] != plan['benchmark_tasks_sha256']
            or data['training_data_sha256'] != plan['training_data_sha256']
            or any(row['resolved'] != 500 for row in data['metrics'].values())):
        raise ValueError('Final comparison does not match the frozen experiment')
    rows = []
    for name, label in [(data['primary'], '主实验 · 两轮最终'),
                        ('Qwen4-LoRA-r128-step2515', '相同 r128 · 一轮结束'),
                        ('Qwen4-35B-A3B', 'Qwen4 底座'), ('GPT-6.1-Sol', 'GPT-6.1-Sol teacher'),
                        ('Qwen-Image-2.1', 'Qwen-Image-2.1')]:
        metric = data['metrics'][name]
        comparison = data['comparisons'].get(name)
        p = '—' if comparison is None else ('&lt;0.001' if comparison['exact_mcnemar_p'] < .001
                                           else f'{comparison["exact_mcnemar_p"]:.3f}')
        rows.append(f'<tr><td>{label}</td><td>{metric["strict_successes"]} / 500</td>'
                    f'<td>{metric["rate"] * 100:.1f}%</td><td>{p}</td></tr>')
    section = ('<section id="training-outcome" style="border:1px solid var(--line);border-radius:14px;background:var(--card);padding:20px;margin:24px 0">'
               '<h2 style="margin:0 0 8px">两轮训练的最终效果</h2>'
               '<p>五套 benchmark 的 500 题评分全部收齐。两轮比一轮的数值提高，但配对 p=0.164，尚未确认显著提升；相对底座的提升显著。当前效果仍低于 teacher 和原生编辑模型。</p>'
               '<table><thead><tr><th>模型</th><th>严格成功</th><th>成功率</th><th>与主实验的配对 p</th></tr></thead><tbody>'
               + ''.join(rows) + '</tbody></table><p><small>双侧精确 McNemar 检验，比较相同 500 个 case；主实验使用事先声明的最终 5030 步 checkpoint。</small></p></section>')
    return section, data


def main():
    snap = json.loads((BASE / 'monitor_snapshot.json').read_text())
    framework = json.loads((BASE / 'framework_note.json').read_text())['text'] if (BASE / 'framework_note.json').exists() else ''
    framework = framework.replace('两组完整训练都在进行中', '的训练进度见下方')
    cst = datetime.timezone(datetime.timedelta(hours=8))
    date = datetime.datetime.fromtimestamp(snap['observed_at'], cst).strftime('%Y-%m-%d %H:%M:%S')
    token = re.search(r'hf_[A-Za-z0-9]{20,}', Path('/home/tiger/.trae/skills/hf-static-pages/SKILL.md').read_text()).group(0)
    session = requests.Session()
    def main_ref():
        response = session.get('https://hf-mirror.com/api/spaces/' + REPO + '/refs',
                               params={'ts': time.time_ns()},
                               headers={'Authorization': 'Bearer ' + token, 'Cache-Control': 'no-cache'}, timeout=30)
        response.raise_for_status()
        branches = [b for b in response.json()['branches'] if b['name'] == 'main']
        if len(branches) != 1 or not branches[0].get('targetCommit'):
            raise RuntimeError('Website main ref is missing or ambiguous')
        return branches[0]['targetCommit']
    main_before = main_ref()
    # Mirror metadata is cached and can disagree with the real branch head; build on the
    # page that the static host actually serves for main, with a cache-busting query.
    html = session.get(PUBLIC + '/index.html?ts=' + str(int(time.time())), timeout=30).content.decode('utf-8')
    if 'id="data-production-v6"' not in html:
        html = session.get('https://hf-mirror.com/spaces/' + REPO + '/resolve/a625cd79c02d6714d0c60f0a23fdcc7d2ec5fb33/index.html',
                           timeout=30).content.decode('utf-8')
    html = re.sub(r'(<span id="dp-v6-date">)[^<]*(</span>)', lambda m: m.group(1) + date + m.group(2), html, count=1)
    if snap.get('status') == 'paused_by_user':
        html = re.sub(r'数据构造已(?:恢复|停止) · GPT-6\.1-Sol',
                      '数据构造已停止 · GPT-6.1-Sol', html, count=1)
    producers = snap.get('producer_processes')
    workers = snap.get('configured_workers')
    if producers is not None and workers is not None:
        html = re.sub(r'CPU-only · \d+ 个(?:进程 × \d+ 路构造并发 · 图像执行同时 \d+ 路|生产进程 · 共 \d+ 路构造并发)。',
                      f'CPU-only · {producers} 个生产进程 · 共 {workers} 路构造并发。', html, count=1)
        html = re.sub(r'CPU-only · \d+ 个生产进程 · 共 \d+ 路构造并发。',
                      f'CPU-only · {producers} 个生产进程 · 共 {workers} 路构造并发。', html, count=1)
    html = re.sub(r'(<strong id="dp-v6-replies" style="font-size:25px">)[^<]*(</strong>)',
                  lambda m: m.group(1) + str(snap['completed_teacher_replies']) + m.group(2), html, count=1)
    html = re.sub(r'(<strong id="dp-v6-candidates" style="font-size:25px">)[^<]*(</strong>)',
                  lambda m: m.group(1) + str(snap['unique_image_verified_candidates']) + m.group(2), html, count=1)
    html = re.sub(r'(<span id="dp-v6-final">)[^<]*(</span>)',
                  lambda m: m.group(1) + str(snap['final_qualified_rows']) + m.group(2), html, count=1)
    html = re.sub(r'Qwen4 八卡全量 SFT 最近训练记录：step \d+，loss [0-9.]+（[^）]*）；当前使用冻结训练集，计划 1 轮。单个 batch 的 loss 用于记录进度。',
                  '当前训练进度见下方「Qwen4 训练进度」。', html, count=1)
    if framework:
        block = f'<p id="dp-v6-framework" style="margin-bottom:0">{framework}</p>'
        if 'id="dp-v6-framework"' in html:
            html = re.sub(r'<p id="dp-v6-framework"[^>]*>.*?</p>', lambda m: block, html, count=1, flags=re.S)
        else:
            start = html.index('<section id="data-production-v6"')
            end = html.index('</section>', start)
            html = html[:end] + block + html[end:]
    specs = list(RUN_SPECS)
    if (SFT / 'main_experiment_plan.json').exists():
        specs.append(('lora_r128_e2', '主实验 · LoRA 秩 128 · H20×8', '#78d4a8'))
    training = {'total_steps': 5030 if len(specs) > 2 else TOTAL_STEPS,
                'smoothing_window': SMOOTH_WINDOW,
                'updated_cst': datetime.datetime.fromtimestamp(time.time(), cst).strftime('%Y-%m-%d %H:%M:%S'),
                'runs': [run_state(*spec, total_steps=5030 if spec[0] == 'lora_r128_e2' else 2515) for spec in specs]}
    section = training_section(training)
    # The rank-64 run used to have its own panel; it now lives in the combined chart.
    html = re.sub(r'<section id="sft-training-r64".*?</section>', '', html, count=1, flags=re.S)
    if 'id="sft-training"' in html:
        html = re.sub(r'<section id="sft-training".*?</section>', lambda m: section, html, count=1, flags=re.S)
    else:
        html = html.replace('<section id="radar">', section + '<section id="radar">', 1)
    eval_section, eval_data = evaluation_panel()
    if eval_section:
        if 'id="checkpoint-evaluation"' in html:
            html = re.sub(r'<section id="checkpoint-evaluation".*?</section>', lambda m: eval_section, html, count=1, flags=re.S)
        else:
            html = html.replace('<section id="radar">', eval_section + '<section id="radar">', 1)
    performance_section, performance_data = performance_panel()
    if performance_section:
        if 'id="inference-performance"' in html:
            html = re.sub(r'<section id="inference-performance".*?</section>', lambda m: performance_section,
                          html, count=1, flags=re.S)
        else:
            html = html.replace('<section id="radar">', performance_section + '<section id="radar">', 1)
    from qwen4_pixel.rl_status import collect as collect_rl
    rl_data = collect_rl(SFT)
    if rl_data:
        step = str(rl_data['optimizer_steps']) if rl_data['optimizer_steps'] is not None else '待首个更新'
        reward = f'{rl_data["known_reward_mean"]:.4f}' if rl_data['known_reward_mean'] is not None else '待奖励返回'
        rl_section = ('<section id="qwen4-rl" style="border:1px solid var(--line);border-radius:14px;background:var(--card);padding:20px;margin:24px 0">'
                      '<h2 style="margin:0 0 8px">Qwen4 RL · 起点 SFT 4500 步</h2>'
                      f'<p><b>{rl_data["phase_label"]}</b> · H20×8 · 已就绪 {rl_data["loaded_ranks"]}/8 ranks · optimizer {step}/100</p>'
                      '<p>512 条已审核 source-only RFT 训练输入，每组 8 个候选；policy 与冻结 reference 均来自选定的 4500 步 checkpoint。'
                      f'当前使用 {escape(rl_data["framework"])} 和框架原生采样，奖励在独立 CPU worker 执行。</p>'
                      f'<p>候选请求 {rl_data["requested_candidates"]} · 已获得完整奖励 {rl_data["completed_outcomes"]} · 已知奖励均值 {reward}</p>'
                      '<p><small>奖励：格式 0.05、执行 0.05、连续效果 0.55、严格成功 0.35；no-op 奖励为 0。服务故障保持 pending。'
                      '只有实际参数变化和 reference 复核通过后才显示“已核验真实更新”。</small></p></section>')
        if 'id="qwen4-rl"' in html:
            html = re.sub(r'<section id="qwen4-rl".*?</section>', lambda m: rl_section, html, count=1, flags=re.S)
        else:
            html = html.replace('<section id="checkpoint-evaluation"', rl_section + '<section id="checkpoint-evaluation"', 1)
    workflow = json.loads((SFT / 'active_workflow.json').read_text())
    agentic_data = None
    if workflow.get('agentic_plan'):
        agentic_plan = json.loads(Path(workflow['agentic_plan']).read_text())
        agentic_root = Path(agentic_plan['root'])
        summary_file = agentic_root / 'summary.json'
        agentic_data = json.loads(summary_file.read_text()) if summary_file.is_file() else {
            'completed_pairs': 0, 'planned_cases': 500, 'all_complete': False, 'suites': {}, 'model_call_counts': {}}
        rows = []
        for suite in agentic_plan['benchmarks']:
            value = agentic_data['suites'].get(suite, {})
            baseline = agentic_plan['baseline_successes'][suite]
            complete = value.get('complete') is True
            final = f'{value["agentic_successes"]}/100（{100 * value["agentic_rate"]:.1f}%）' if complete else f'待完成 {value.get("paired_cases", 0)}/100'
            delta = f'{value["delta_pp"]:+.1f} pp' if complete else '—'
            gains = f'{value["gained"]} / {value["lost"]}' if complete else '—'
            rows.append(f'<tr><td>{escape(suite)}</td><td>{baseline}/100（{baseline:.1f}%）</td>'
                        f'<td>{final}</td><td>{delta}</td><td>{gains}</td></tr>')
        finished = agentic_data['completed_pairs']
        paired = agentic_data.get('paired', {})
        conclusion = (f'全部500题完成：单次 {paired["baseline_successes"]}/500，agentic '
                      f'{paired["agentic_successes"]}/500，变化 {paired["delta_pp"]:+.1f} pp；'
                      f'双侧精确McNemar p={paired["exact_mcnemar_p"]:.4g}。'
                      if agentic_data['all_complete'] else f'已完成评分 {finished}/500；未完成题不补0，暂不下总体质量结论。')
        section = ('<section id="agentic-refine" style="border:1px solid var(--line);border-radius:14px;background:var(--card);padding:20px;margin:24px 0">'
                   '<h2 style="margin:0 0 8px">GPT-6.1-Sol：单次调用 vs agentic refine</h2>'
                   '<p>原来的五套固定benchmark，各100题。首轮复用同题单次结果，后面最多两轮看执行错误/编辑图，'
                   '由模型自己finish或refine。目标图与裁判反馈不进入agent，最终采用最后有效图。</p>'
                   f'<p><b>{conclusion}</b></p><table><thead><tr><th>Benchmark</th><th>单次调用</th>'
                   '<th>Agentic（最多3次）</th><th>变化</th><th>新增成功 / 回退</th></tr></thead><tbody>'
                   + ''.join(rows) + '</tbody></table><p><small>新增计算预算单独标注；调用数含首轮。'
                   '下方多边形图中的粉色线表示agentic，只画该套100题评分完成的轴。</small></p></section>')
        if 'id="agentic-refine"' in html:
            html = re.sub(r'<section id="agentic-refine".*?</section>', lambda m: section, html, count=1, flags=re.S)
        else:
            html = html.replace('<section id="checkpoint-evaluation"', section + '<section id="checkpoint-evaluation"', 1)
    qwen_agentic_data = []
    for plan_path in workflow.get('qwen_agentic_plans', []):
        arm = json.loads(Path(plan_path).read_text())
        summary_file = Path(arm['root']) / 'summary.json'
        data = json.loads(summary_file.read_text()) if summary_file.is_file() else {
            'completed_pairs': 0, 'all_complete': False, 'suites': {}}
        qwen_agentic_data.append({'plan': arm['model_name'], 'baseline': arm['baseline_model'],
                                 'state': arm.get('evaluation_state', 'complete' if data['all_complete'] else 'pending'),
                                 'summary': data})
    if qwen_agentic_data:
        tables = []
        for arm, plan_path in zip(qwen_agentic_data, workflow['qwen_agentic_plans']):
            plan = json.loads(Path(plan_path).read_text())
            data = arm['summary']
            if arm['state'] == 'stopped_by_user':
                tables.append(f'<h3>{escape(arm["baseline"])}</h3><p>已按用户要求停止。'
                              f'仅完成 {data["completed_pairs"]} 题试运行，未启动500题完整评测；不计入正式成绩。</p>')
                continue
            rows = []
            for suite in plan['benchmarks']:
                value = data['suites'].get(suite, {})
                complete = value.get('complete') is True
                final = f'{value["agentic_successes"]}/100' if complete else f'待完成 {value.get("paired_cases", 0)}/100'
                delta = f'{value["delta_pp"]:+.1f} pp' if complete else '—'
                p = f'{value["exact_mcnemar_p"]:.4g}' if complete else '—'
                rows.append(f'<tr><td>{escape(suite)}</td><td>{plan["baseline_successes"][suite]}/100</td>'
                            f'<td>{final}</td><td>{delta}</td><td>{p}</td></tr>')
            paired = data.get('paired', {})
            conclusion = (f'单次 {paired["baseline_successes"]}/500 → agentic {paired["agentic_successes"]}/500；'
                          f'{paired["delta_pp"]:+.1f} pp，配对 p={paired["exact_mcnemar_p"]:.4g}。'
                          if data['all_complete'] else f'已完成最终评分 {data["completed_pairs"]}/500；完整结果待评测完成。')
            tables.append(f'<h3>{escape(arm["baseline"])}</h3><p>{conclusion}</p><table><thead><tr>'
                          '<th>Benchmark</th><th>单次</th><th>Agentic ≤3次</th><th>变化</th><th>配对 p</th>'
                          '</tr></thead><tbody>' + ''.join(rows) + '</tbody></table>')
        release = workflow.get('qwen_agentic_gpu_release_after_completion', {})
        gpu_note = ('<p><b>本轮 A800×8 推理已停止，显存已释放。</b>每卡仅保留约 '
                    + str(release['max_memory_mib']) + ' MiB 弹性 keepalive；底座评测不自动续跑。</p>'
                    if release.get('status') == 'released_verified' else '')
        section = ('<section id="qwen-agentic" style="border:1px solid var(--line);border-radius:14px;'
                   'background:var(--card);padding:20px;margin:24px 0"><h2>Qwen：看执行结果后自主修改</h2>'
                   '<p>与 GPT 使用同样500题、原图和工具权限。首轮复用单次输出，追加最多两轮；'
                   '模型只看原图、自己的结果图和执行错误，自主结束或修改。目标图和裁判反馈不进入模型。'
                   '最终取最后有效图；未完成不计为失败。图例单独注明额外调用预算。</p>'
                   + gpu_note + ''.join(tables) + '<p><a href="sft-checkpoints.html">查看全部 SFT checkpoint 成绩</a>'
                   ' · <a href="sft-checkpoints.json">下载完整成绩 JSON</a>'
                   ' · <a href="sft-training.json">训练与 loss 曲线数据</a></p></section>')
        if 'id="qwen-agentic"' in html:
            html = re.sub(r'<section id="qwen-agentic".*?</section>', lambda m: section, html, count=1, flags=re.S)
        else:
            html = html.replace('<section id="checkpoint-evaluation"', section + '<section id="checkpoint-evaluation"', 1)
    outcome_section, outcome_data = outcome_panel()
    if outcome_section:
        if 'id="training-outcome"' in html:
            html = re.sub(r'<section id="training-outcome".*?</section>', lambda m: outcome_section,
                          html, count=1, flags=re.S)
        else:
            html = html.replace('<section id="checkpoint-evaluation"',
                                outcome_section + '<section id="checkpoint-evaluation"', 1)
    radar = BASE / 'web/publish/sft-radar.png'
    if radar.is_file():
        radar_inline = 'data:image/png;base64,' + base64.b64encode(radar.read_bytes()).decode('ascii')
        summary = json.loads((BASE / 'web/publish/sft-radar.json').read_text())
        rates = {m: {s: summary['cells'][s][m]['strict_success_rate'] for s in summary['benchmarks']} for m in summary['models']}
        rows = ''.join('<tr><td>' + escape(m) + '</td>' + ''.join(
            '<td>' + (f'{100 * rates[m][s]:.0f}%' if rates[m][s] is not None
                      else '待完成（' + str(summary['cells'][s][m]['resolved']) + '/' + str(summary['cells'][s][m]['scheduled']) + '）')
            + '</td>' for s in summary['benchmarks']) + '</tr>' for m in summary['models'])
        head = ''.join('<th>' + s + '</th>' for s in summary['benchmarks'])
        section = ('<section id="sft-radar" style="border:1px solid var(--line);border-radius:14px;background:var(--card);padding:20px;margin:24px 0">'
                   '<h2 style="margin:0 0 6px">微调后的 Qwen4 与基线模型对比（多 benchmark 严格成功率）</h2>'
                   '<p style="margin:0 0 10px">每套benchmark使用同样100个固定测试样本。虚线为单次调用基线；实线为微调模型及新增agentic对照（如图例）。'
                   '各轴只展示该 benchmark 全部 100 题评完后的成功率；待完成轴留空，曲线在此断开，五套全部完成后再闭合。'
                   '严格成功要求四项评分均不低于 4/5 且目标区域完整。</p>'
                   '<img src="' + radar_inline + '" alt="微调模型与基线模型的多 benchmark 雷达图" style="width:min(100%,820px);display:block;margin:0 auto">'
                   '<table style="border-collapse:collapse;margin-top:10px;font-size:14px"><tr><th></th>' + head + '</tr>' + rows + '</table></section>')
        if 'id="sft-radar"' in html:
            html = re.sub(r'<section id="sft-radar".*?</section>', lambda m: section, html, count=1, flags=re.S)
        else:
            html = html.replace('<section id="radar">', section + '<section id="radar">', 1)
    if 'href="#sft-training"' not in html:
        html = html.replace('<a href="#data-production-v6">', '<a href="#sft-training">训练进度</a><a href="#data-production-v6">', 1)
    public = {'observed_at': snap['observed_at'], 'updated_cst': date,
              'input_tasks': snap.get('current_input_tasks', 3852),
              'configured_workers': workers, 'producer_processes': producers,
              'completed_teacher_replies': snap['completed_teacher_replies'],
              'unique_image_verified_candidates': snap['unique_image_verified_candidates'],
              'final_qualified_rows': snap['final_qualified_rows'], 'record_states': snap['record_states'],
              'record_states_observed_at': snap.get('record_states_observed_at'),
              'candidate_mode_counts': snap.get('candidate_mode_counts', {}),
              'resume': {'state': snap.get('status', 'unknown'), 'tag': snap.get('resume_tag'),
                         'rate_limited': any(s.get('rate_limited', False) for s in snap['shards'])},
              'current_frozen_sft_rows': 20120, 'current_rft_rows': 11353, 'current_ti_rows': 8767}
    out = BASE / 'web/publish'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'index.html').write_text(html)
    (out / 'data-production-v6.json').write_text(json.dumps(public, ensure_ascii=False, indent=2) + '\n')
    (out / 'sft-training.json').write_text(json.dumps(training, ensure_ascii=False) + '\n')
    if eval_data is not None:
        (out / 'sft-evaluation.json').write_text(json.dumps(eval_data, ensure_ascii=False, indent=2) + '\n')
    if performance_data is not None:
        (out / 'sft-inference-speed.json').write_text(json.dumps(performance_data, ensure_ascii=False, indent=2) + '\n')
    if outcome_data is not None:
        (out / 'sft-outcome.json').write_text(json.dumps(outcome_data, ensure_ascii=False, indent=2) + '\n')
    if rl_data is not None:
        (out / 'qwen4-rl.json').write_text(json.dumps(rl_data, ensure_ascii=False, indent=2) + '\n')
    if agentic_data is not None:
        (out / 'agentic-refine.json').write_text(json.dumps(agentic_data, ensure_ascii=False, indent=2) + '\n')
    if qwen_agentic_data:
        (out / 'qwen-agentic.json').write_text(json.dumps(qwen_agentic_data, ensure_ascii=False, indent=2) + '\n')
    api = HfApi(endpoint='https://hf-mirror.com', token=token)
    info = api.upload_folder(repo_id=REPO, repo_type='space', folder_path=str(out),
                             allow_patterns=['index.html', 'data-production-v6.json', 'sft-training.json', 'sft-evaluation.json', 'sft-inference-speed.json', 'sft-radar.png', 'sft-radar.json', 'sft-outcome.json', 'qwen4-rl.json', 'agentic-refine.json', 'qwen-agentic.json', 'sft-checkpoints.html', 'sft-checkpoints.json'],
                             commit_message='Refresh data production and combined SFT loss chart')
    checks = {}
    names = ['data-production-v6.json', 'sft-training.json', 'index.html']
    if eval_data is not None:
        names.append('sft-evaluation.json')
    if performance_data is not None:
        names.append('sft-inference-speed.json')
    if outcome_data is not None:
        names.append('sft-outcome.json')
    if rl_data is not None:
        names.append('qwen4-rl.json')
    if agentic_data is not None:
        names.append('agentic-refine.json')
    if qwen_agentic_data:
        names.append('qwen-agentic.json')
    for extra in ['sft-checkpoints.html', 'sft-checkpoints.json']:
        if (out / extra).is_file():
            names.append(extra)
    for name in names:
        expected = (out / name).read_bytes()
        for attempt in range(6):  # the static host rebuilds asynchronously after a commit
            got = session.get(PUBLIC + '/' + name + '?ts=' + str(int(time.time() * 1000)), headers={'Cache-Control': 'no-cache'}, timeout=30)
            got.raise_for_status()
            payload = html_payload(got.content, REPO) if name.endswith('.html') else got.content
            same = payload == expected
            if not same and name.endswith('.html'):
                # Hosting also injects social meta tags whose wording can change; ignore them.
                strip = lambda s: re.sub(rb'<meta (?:property="og:[^"]*"|name="twitter:[^"]*")[^>]*>', b'', s)
                same = strip(payload) == strip(expected)
            if same:
                break
            time.sleep(15)
        else:
            raise SystemExit('public readback differs after retries: ' + name)
        checks[name] = {'bytes': len(payload), 'sha256': hashlib.sha256(payload).hexdigest()}
    main_after = main_ref()
    receipt = {'at': time.time(), 'commit': info.oid, 'main_ref_before': main_before,
               'main_ref_after': main_after, 'checks': checks, 'url': PUBLIC + '/index.html'}
    (BASE / 'web/publish_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({'commit': info.oid, 'candidates': public['unique_image_verified_candidates'],
                      'steps': {r['key']: r['step'] for r in training['runs']}, 'verified': True}))


if __name__ == '__main__':
    main()
