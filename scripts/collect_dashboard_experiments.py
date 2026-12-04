"""Public, artifact-backed SFT/RL/input-ablation evidence for the dashboard."""
from __future__ import annotations
import datetime as dt
import html
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT = Path(os.environ.get('QWEN_PIXEL_PROJECT', Path(__file__).resolve().parents[1]))


def full_sft_stop_verification(folder, run_name, pointer, policy, lifecycle, latest):
    spec = importlib.util.spec_from_file_location('full_sft_stop_status',
        Path(__file__).with_name('full_sft_stop_status.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.verified_stop(folder, run_name, pointer, policy, lifecycle, latest)


def read(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def lines(path):
    if not path.exists():
        return []
    result = []
    for line in path.read_text().splitlines():
        try:
            result.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return result


def checkpoint_verdict_counts(tasks, folder, grades, classify):
    """Count frozen execution verdicts; raw scorer labels do not close cases."""
    scores = {row['case_id']: row for row in grades}
    counts = {status: 0 for status in ['judged', 'method_failure', 'execution_budget_failure',
              'generation_pending', 'score_pending', 'service_pending', 'execution_pending']}
    passed = 0
    fields = ['instruction_adherence', 'preservation', 'visual_quality', 'target_extent_score']
    for task in tasks:
        case = folder / 'cases' / task['id']
        score = scores.get(task['id'], {})
        verdict = classify(task, read(case / 'result.json'), score, case)
        status = verdict['status']
        if status == 'judged':
            judge = score.get('judge', {})
            if (not all(type(judge.get(k)) in (int, float) and 1 <= judge[k] <= 5 for k in fields)
                    or type(judge.get('target_extent_complete')) is not bool):
                status = 'score_pending'
            else:
                passed += all(judge[k] >= 4 for k in fields) and judge['target_extent_complete'] is True
        counts[status] += 1
    completed = counts['judged'] + counts['method_failure'] + counts['execution_budget_failure']
    return {'completed': completed, 'judged': counts['judged'],
            'method_failures': counts['method_failure'],
            'execution_budget_failures': counts['execution_budget_failure'], 'image_pass': passed,
            'pending': {key: value for key, value in counts.items() if key.endswith('_pending')},
            'verdicts_complete': completed == len(tasks),
            'overall_pass_rate': None, 'final_comparison_ready': False}


def frozen_checkpoint_classifier(base, commit):
    folder = base / 'training_code' / commit / 'benchmarks/five_suite_20261128'
    path = folder / 'reconcile_editval_scores.py'
    name = 'dashboard_frozen_verdicts_' + commit
    if name not in sys.modules:
        sys.path.insert(0, str(folder))
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name].classify


def public_lifecycle(value):
    return {k:value[k]for k in ['status','started_at','ended_at','exit_code']if k in value}


def evaluation(summary):
    if not summary:
        return None
    return {k: summary.get(k) for k in ['tasks', 'parsed', 'executed', 'judge_pass',
                                       'judge_pending', 'overall_pass_rate', 'decode_policy']}


def training(folder, label, cohort, dataset_rows, budget, seed):
    path = ROOT / 'outputs' / folder
    metrics = lines(path / 'train/metrics.jsonl')
    latest = metrics[-1] if metrics else {}
    checkpoints = sorted((path / 'train').glob('checkpoint-*'),
                         key=lambda p: int(p.name.split('-')[-1]))
    checkpoint = checkpoints[-1] if checkpoints else None
    config = read(checkpoint / 'run_state.json') if checkpoint else {}
    adapter = read(checkpoint / 'adapter_config.json') if checkpoint else {}
    gradient = read(path / 'train/gradient_check.json')
    curve = []
    for i in sorted(set([*range(0, len(metrics), 10), len(metrics)-1])):
        if i < 0:
            continue
        window = metrics[max(0, i-29):i+1]
        curve.append([metrics[i]['supervised_tokens'], sum(r['loss'] for r in window)/len(window)])
    args = config.get('arguments', {})
    ev = evaluation(read(path / 'eval/summary.json'))
    tail = metrics[-100:]
    previous = metrics[-200:-100]
    return {'id': folder, 'name': label, 'cohort': cohort,
            'model': Path(adapter.get('base_model_name_or_path', args.get('model', 'Qwen3.8-27B'))).name,
            'dataset_rows': dataset_rows, 'budget': budget, 'seed': args.get('seed', seed),
            'step': latest.get('step'), 'assistant_tokens': latest.get('supervised_tokens'),
            'last_loss': latest.get('loss'), 'elapsed_hours': latest.get('elapsed_seconds', 0)/3600 if latest else None,
            'rank': adapter.get('r', 16), 'learning_rate': args.get('lr'),
            'max_seq_len': args.get('max_seq_len', 8192),
            'assistant_only_loss': gradient.get('assistant_only_loss'),
            'nonzero_update_verified': gradient.get('first_step_nonzero_grad'),
            'checkpoint_present': bool(checkpoint and (checkpoint / 'adapter_model.safetensors').exists()),
            'checkpoint': checkpoint.name if checkpoint else None, 'curve': curve, 'evaluation': ev,
            'last100_loss': sum(r['loss'] for r in tail)/len(tail) if tail else None,
            'previous100_loss': sum(r['loss'] for r in previous)/len(previous) if previous else None,
            'nominal_sample_occurrences': latest.get('step', 0) * args.get('accum', 2),
            'nominal_passes': latest.get('step', 0) * args.get('accum', 2) / dataset_rows,
            'status': '训练与评测产物已保存' if ev else '训练曲线已保存；完整评测未闭合'}


def full_sft_sources(base, pointer):
    """Ordered (run_name, train_dir) pairs: a continuation's parent first, then the current run."""
    current = pointer.get('run_name', 'full_sft27_native_fsdp8_v1')
    parent = pointer.get('resumed_from_run')
    sources = [(parent, base / 'runs' / parent / 'train')] if parent else []
    return sources + [(current, base / 'runs' / current / 'train')]


def collect():
    sft = [training(name, label, '8m', rows, 8000000, seed) for name, label, rows, seed in [
        ('star_comparison_rft_v1', '纯 RFT · seed 42', 8601, 42),
        ('star_comparison_mixed_v1', 'RFT + TI · seed 42', 12006, 42),
        ('star_comparison_rft_seed43', '纯 RFT · seed 43', 8601, 43),
        ('star_comparison_mixed_seed43', 'RFT + TI · seed 43', 12006, 43)]]
    ratio_folder = ROOT / 'outputs/paired_method_sft_20261125'
    exposure = read(ratio_folder / 'exposure.json')
    ratios = []
    for name, fraction in [('ti00', 0), ('ti25', .25), ('ti50', .5)]:
        item = training('paired_method_sft_20261125/' + name, f'TI {fraction:.0%}', 'ratio', 256, 1000000, 20261125)
        item.update(ti_row_fraction=fraction, ti_token_fraction=exposure.get(name, {}).get('ti_token_fraction'),
                    includes_retired_source='instructpix2pix' in exposure.get(name, {}).get('source_tokens', {}))
        ratios.append(item)
    deterministic = []
    for name, label in [('zero_shot_deterministic', '原生 Qwen 27B'),
                        ('rl_initial_deterministic', 'SFT 起点'),
                        ('rl_updated_deterministic', 'SFT + RL · seed 125')]:
        deterministic.append({'name': label, 'evaluation': evaluation(read(ratio_folder / name / 'summary.json'))})
    deterministic.append({'name': 'SFT + RL · seed 126',
                          'evaluation': evaluation(read(ROOT / 'outputs/rl_smoke_en_seed126_20261125/eval/summary.json'))})
    rl_runs = []
    for name in ['rl_smoke_en_20261125', 'rl_smoke_en_seed126_20261125']:
        folder = ROOT / 'outputs' / name
        item = read(folder / 'train/summary.json'); config = item.get('configuration', {})
        rl_runs.append({'name': name, 'algorithm': item.get('algorithm'), 'seed': config.get('seed'),
                        'groups': item.get('groups'), 'updates': item.get('optimizer_updates'),
                        'nonzero_update': item.get('nonzero_update_verified'),
                        'reference_unchanged': item.get('initial_reference_sha256') == item.get('final_reference_sha256'),
                        'group_size': config.get('group_size'), 'lr': config.get('lr'), 'beta': config.get('beta'),
                        'max_new_tokens': config.get('max_new_tokens'),
                        'checkpoint_present': (folder / 'train/final_adapter/adapter_model.safetensors').exists(),
                        'groups_detail': [{k: r.get(k) for k in ['group', 'rewards', 'reward_std', 'updated', 'grad_norm', 'parameter_delta_l1']}
                                          for r in item.get('groups_detail', [])]})
    legacy_pairs = {}
    for stage in ['pre', 'post']:
        records = [r for p in (ROOT / 'outputs/rl_smoke_en_20261125' / stage).glob('shard*/results.jsonl') for r in lines(p)]
        if len({r['id'] for r in records}) != len(records):
            raise ValueError('Duplicate legacy RL evaluation case')
        legacy_pairs[stage] = {r['id']: r for r in records}
    a, b = legacy_pairs['pre'], legacy_pairs['post']
    matched = bool(a and b) and a.keys() == b.keys() and all(a[k]['instruction'] == b[k]['instruction'] and a[k].get('serializer_version') == b[k].get('serializer_version') for k in a)
    legacy = {'matched': matched, 'tasks': len(a),
              'pre_pass': sum((r.get('judge') or {}).get('pass') is True for r in a.values()),
              'post_pass': sum((r.get('judge') or {}).get('pass') is True for r in b.values())}
    if matched:
        legacy['gained'] = sum(not (a[k].get('judge') or {}).get('pass') and (b[k].get('judge') or {}).get('pass') is True for k in a)
        legacy['lost'] = sum((a[k].get('judge') or {}).get('pass') is True and not (b[k].get('judge') or {}).get('pass') for k in a)
    raw_rgb = read(ROOT / 'outputs/gpt61_rgb_gain_val64_v1/paired_summary.json')
    rgb = {k: raw_rgb.get(k) for k in ['paired_evaluated', 'image_only_passed', 'image_rgb_passed',
                                       'net_gain_pp', 'mcnemar_exact_p', 'paired_bootstrap_95ci_pp', 'resolution']}
    rgb['modes'] = {name: {k: value.get(k) for k in ['completed', 'passed', 'executed', 'mean_input_tokens', 'mean_output_tokens']}
                    for name, value in raw_rgb.get('modes', {}).items()}
    editval = ROOT / 'benchmarks/five_suite_20261128/inputs/editval200_v1'
    runs = ROOT / 'benchmarks/five_suite_20261128/runs/editval200_v1'
    core = {'validation': read(editval / 'manifest.json'),
            'preparation': public_lifecycle(read(ROOT / 'benchmarks/five_suite_20261128/runs/editval200_preparation_v3.json') or read(ROOT / 'benchmarks/five_suite_20261128/runs/editval200_preparation_v1.json')),
            'references': [{'name': name, 'summary': read(runs / name / 'summary.json'),
                            'ready': bool(read(runs / name / 'model_ready.json'))} for name in
                           ['GPT-6.1-Sol', 'Qwen-Image-2.1', 'Qwen3.8-27B', 'Qwen3.5-9B', 'Qwen-Pixel-SFT-27B']],
            'checkpoint_quality': [read(p) for p in sorted(runs.glob('SFT-*/summary.json'))],
            'rl_quality': [read(p) for p in sorted(runs.glob('RL-*/summary.json'))]}
    base=ROOT/'benchmarks/five_suite_20261128'
    smoke = base / 'runs/core_rl_engineering_v1'
    smoke_identity = read(smoke / 'run_identity.json')
    smoke_metrics = lines(smoke / 'metrics.jsonl')
    smoke_outcomes = [read(p) for p in sorted(smoke.glob('group_*/sample_*/outcome.json'))]
    smoke_summary = read(smoke / 'summary.json')
    smoke_ready = read(smoke / 'model_ready.json')
    core['rl_engineering'] = {
        'scope': 'engineering_smoke',
        'lifecycle': public_lifecycle(read(base / 'runs/core_rl_engineering_h20_v2.json')),
        'initial_environment_failure': public_lifecycle(read(base / 'runs/core_rl_engineering_h20_v1.json')),
        'model_loaded': smoke_ready.get('model_loaded') is True,
        'tasks': read(base / 'inputs/core_rl_engineering_v1/manifest.json').get('cases'),
        'tasks_sha256': smoke_identity.get('tasks_sha256'),
        'prompt_sha256': smoke_identity.get('prompt_sha256'),
        'saved_completions': len(list(smoke.glob('group_*/sample_*/completion.txt'))),
        'completed_outcomes': len(smoke_outcomes),
        'image_judged': sum(r.get('judge') is not None for r in smoke_outcomes),
        'judge_pending': sum(r.get('judge_pending') is True for r in smoke_outcomes),
        'optimizer_updates': max([r.get('optimizer_updates', 0) for r in smoke_metrics] + [0]),
        'groups': [{k: r.get(k) for k in ['group', 'rewards', 'reward_std', 'updated', 'reason',
                    'optimizer_updates', 'grad_norm', 'parameter_delta_l1', 'mean_token_kl']}
                   for r in smoke_metrics],
        'completed_requested_updates': smoke_summary.get('completed_requested_updates') is True,
        'reference_unchanged': (smoke_summary.get('initial_reference_sha256') ==
                                smoke_summary.get('final_reference_sha256')) if smoke_summary else None,
        'formal_start_selected': False,
    }
    audit_v4=base/'runs/sft_curve_data_audit_v4_retry1.json'
    if not audit_v4.exists():audit_v4=base/'runs/sft_curve_data_audit_v4.json'
    audit_v3=base/'runs/sft_curve_data_audit_v3.json'
    audit_v2=base/'runs/sft_curve_data_audit_v2.json'
    active_audit=audit_v4 if audit_v4.exists()else audit_v3 if audit_v3.exists()else audit_v2
    audit_log=lines(active_audit.with_suffix('.log')if active_audit.exists()else base/'runs/sft_curve_data_audit_v1.log')
    core['training_data_audit']={'lifecycle':public_lifecycle(read(active_audit)or read(base/'runs/sft_curve_data_audit_v1.json')),
                                 'progress':read(base/('sft_curve_data_v2' if active_audit==audit_v4 else 'sft_curve_data_v1')/'status.json')or(audit_log[-1]if audit_log else{})}
    progress=core['training_data_audit']['progress']
    safe_keys=['state','phase','input_rows','full_test_protection','full_test_coverage','elapsed_seconds','training_rows','final_frozen','training_started','workers','audit_version','durable_completed_rows']
    core['training_data_audit']['progress']={k:progress[k]for k in safe_keys if k in progress}
    core['training_data_audit']['progress']['counts']={k:v for k,v in progress.get('counts',{}).items()if k in ['eligible_pending_full_test_protection','excluded']}
    next_data = read(base / 'sft_curve_data_next_v2/manifest.json')
    next_receipt = read(base / 'runs/sft_next_snapshot_readback_cycle17.json')
    if not next_data or next_receipt.get('status') != 'passed':
        next_data = read(base / 'sft_curve_data_next_v1/manifest.json')
        next_receipt = read(base / 'runs/sft_next_snapshot_readback_cycle16.json')
    latest_data = read(base / 'sft_curve_data_next_v3/manifest.json')
    latest_receipt = read(base / 'runs/sft_next_snapshot_readback_cycle18.json')
    if latest_receipt.get('status') == 'passed' and latest_receipt.get('train_sha256') == latest_data.get('train_sha256'):
        next_data, next_receipt = latest_data, latest_receipt
    pointer = read(base / 'runs/current_next_training_snapshot.json')
    if pointer:
        manifest_path, readback_path = (base / pointer['manifest_path']).resolve(), (base / pointer['readback_path']).resolve()
        if manifest_path.is_relative_to(base.resolve()) and readback_path.is_relative_to(base.resolve()):
            current_data, current_receipt = read(manifest_path), read(readback_path)
            if current_receipt.get('status') == 'passed' and current_data.get('train_sha256') == pointer.get('train_sha256') == current_receipt.get('train_sha256'):
                next_data, next_receipt = current_data, current_receipt
    core['next_training_data'] = ({k: next_data.get(k) for k in
        ['training_rows', 'base_training_rows', 'added_rows', 'training_started', 'train_sha256']}
        if next_receipt.get('status') == 'passed' and next_receipt.get('train_sha256') == next_data.get('train_sha256') else {})
    budget_dir = base / 'sft_qwen9_budget_v1'
    budget = read(budget_dir / 'status.json')
    core['qwen9_budget'] = {
        'lifecycle': public_lifecycle(read(base / 'runs/qwen9_training_budget_v1.json')),
        'progress': {k: budget.get(k) for k in ['state', 'processed', 'input_rows', 'training_rows', 'counts'] if k in budget},
        'first_example_encoded': read(budget_dir / 'completed/00000000.json').get('status') == 'eligible',
        'training_started': False,
    }
    core['judge_repair']={'modelhub_retired_errors_observed':True,
                         'native_dimension_mismatch_observed':True,
                         'canary':public_lifecycle(read(base/'runs/paper_judge_two_image_canary_v3.json')),
                         'canary_passed':read(base/'runs/paper_judge_two_image_canary_v3/passed.json'),
                         'scorer':public_lifecycle(read(base/'runs/editval_paper_scoring_v3.json'))}
    reconciled=read(base/'runs/paper_scores_v3/reconciled_summary.json')
    live_snapshot=read(base/'runs/paper_scores_v3/live_snapshot_summary.json')
    if live_snapshot.get('updated',0)>reconciled.get('updated',0):reconciled=live_snapshot
    verified_protocol=read(base/'runs/paper_scores_v3/reconciled_v2_summary.json')
    # A newer generation-only preview can count reserved cases as answers.
    # Prefer the verifier that distinguishes reservations and completed replies.
    if (verified_protocol.get('judge_protocol') == 'paper_gpt56sol_two_image_low_v3'
            and verified_protocol.get('reconciler_sha256')):
        reconciled = verified_protocol
    fresh_scores=reconciled or read(base/'runs/paper_scores_v3/summary.json')
    if fresh_scores and not reconciled:
        # The scorer may be inside a long batch. Read completed per-case files
        # so the page reflects real arrivals before that batch finishes.
        latest=fresh_scores.setdefault('suites',{}).setdefault('editval',{}).setdefault('models',{})
        for item in core['references']:
            completed=[read(p)for p in (base/'runs/paper_scores_v3/editval'/item['name']).glob('*.json')]
            graded=[r for r in completed if r.get('status')=='judged']
            failed=sum(r.get('status')=='method_failure'for r in completed)
            passed=sum(r.get('image_pass')is True for r in graded)
            latest[item['name']]={'recorded':len(completed),'judged':len(graded),'image_pass':passed,
                'method_failures':failed,'score_pending':sum(r.get('status')=='score_pending'for r in completed),
                'output_unavailable':sum(r.get('status')=='output_unavailable'for r in completed),
                'mean_score_on_judged':sum(r['mean_score']for r in graded)/len(graded)if graded else None,
                'overall_pass_rate':passed/200 if len(graded)+failed==200 else None,
                'final_comparison_ready':len(graded)+failed==200}
    core['new_judge_scores']=fresh_scores
    if fresh_scores:
        for item in core['references']:
            score=fresh_scores.get('suites',{}).get('editval',{}).get('models',{}).get(item['name'])
            if score:
                item['summary']=score
                item['summary']['judge_protocol']=fresh_scores.get('judge_protocol')
    if reconciled:
        quality=[]
        for name,score in reconciled.get('suites',{}).get('editval',{}).get('models',{}).items():
            if not name.startswith('SFT-'):continue
            source=read(base/'runs/editval200_v1'/name/'checkpoint_source.json')
            quality.append({'name':name,**score,**{k:source.get(k)for k in ['step','dataset_passes','training_rows','training_data_sha256']}})
        core['checkpoint_quality']=sorted(quality,key=lambda row:row.get('step') or 0)
    # A completed independently verified evaluation takes precedence over an
    # older reconciler process that has not loaded updated failure recognition.
    for folder in (base/'runs/editval200_v1').glob('SFT-*'):
        final = read(folder/'verified_final_evaluation.json')
        identity = read(folder/'eval_run.json')
        if (final.get('final_comparison_ready') is True and final.get('completed') == 200
                and final.get('tasks_sha256') == identity.get('tasks_sha256')):
            source = read(folder/'checkpoint_source.json')
            core['checkpoint_quality'] = [row for row in core['checkpoint_quality'] if row.get('name') != folder.name]
            core['checkpoint_quality'].append({**final,**{k:source.get(k) for k in
                ['step','dataset_passes','training_rows','training_data_sha256']}})
    core['checkpoint_quality'].sort(key=lambda row:row.get('step') or 0)
    training_run=next((name for name in ['core_sft_full_v3','core_sft_full_v2','core_sft_full_v1']
                      if (base/'runs'/name/'launch.json').exists()),'core_sft_full_v1')
    new_metrics=lines(base/'runs'/training_run/'train/metrics.jsonl')
    launch=read(base/'runs'/training_run/'launch.json')
    core['long_sft']={'phase':launch.get('phase','not_started'),'training_rows':launch.get('training_rows'),
                      'planned_epochs':launch.get('planned_epochs'),'latest':{k:new_metrics[-1].get(k)for k in ['step','loss','supervised_tokens','dataset_passes','unique_sample_ids']}if new_metrics else{}}
    core['long_sft']['run_name'] = training_run
    core['long_sft']['curve'] = [[new_metrics[i]['supervised_tokens'],
        sum(r['loss'] for r in new_metrics[max(0, i-29):i+1]) / len(new_metrics[max(0, i-29):i+1])]
        for i in sorted(set([*range(0, len(new_metrics), 10), len(new_metrics)-1])) if i >= 0]
    fsdp_pointer = read(base / 'runs/current_fsdp8_training.json')
    if fsdp_pointer:
        fsdp_name = fsdp_pointer['run_name']
        smoke_name = fsdp_pointer['smoke_name']
        fsdp_dir, smoke_dir = base / 'runs' / fsdp_name / 'train', base / 'runs' / smoke_name / 'train'
        fsdp_metrics = lines(fsdp_dir / 'metrics.jsonl')
        smoke_metrics = lines(smoke_dir / 'metrics.jsonl')
        ready = [read(p) for p in fsdp_dir.glob('model_ready_rank*.json')]
        smoke_ready = [read(p) for p in smoke_dir.glob('model_ready_rank*.json')]
        lifecycle = public_lifecycle(read(base / 'runs' / (fsdp_name + '.json')))
        smoke_lifecycle = public_lifecycle(read(base / 'runs' / (smoke_name + '.json')))
        verified = read(fsdp_dir / 'gradient_check.json').get('nonzero_update') is True
        core['eight_gpu_sft'] = {'priority': 'highest', 'gpu_count': 8, 'hardware': 'A800',
            'commit_sha': fsdp_pointer['commit_sha'], 'lifecycle': lifecycle,
            'loaded_ranks': len(ready), 'optimizer_updates': len(fsdp_metrics),
            'nonzero_update_verified': verified, 'global_batch': 8, 'source_global_batch': 2,
            'smoke': {'lifecycle': smoke_lifecycle, 'loaded_ranks': len(smoke_ready),
                      'optimizer_updates': len(smoke_metrics),
                      'nonzero_update_verified': read(smoke_dir / 'gradient_check.json').get('nonzero_update') is True,
                      'checkpoint_saved': bool(read(smoke_dir / 'summary.json').get('checkpoint'))}}
        if fsdp_metrics and verified and len(ready) == 8:
            source = ready[0]['source_sample_occurrences']
            combined = [r for r in new_metrics if r.get('optimized_sample_occurrences', 0) <= source] + fsdp_metrics
            core['long_sft'].update(run_name=fsdp_name, phase='eight_gpu_training',
                latest={k: fsdp_metrics[-1].get(k) for k in ['step', 'loss', 'supervised_tokens', 'dataset_passes', 'global_batch', 'distributed_updates']},
                curve=[[combined[i]['supervised_tokens'], sum(r['loss'] for r in combined[max(0, i-29):i+1]) / len(combined[max(0, i-29):i+1])]
                       for i in sorted(set([*range(0, len(combined), 10), len(combined)-1])) if i >= 0])
    q9_metrics = lines(base / 'runs/core_sft_qwen9_v1/train/metrics.jsonl')
    q9_launch = read(base / 'runs/core_sft_qwen9_v1/launch.json')
    core['qwen9_long_sft'] = {
        'lifecycle': public_lifecycle(read(base / 'runs/core_sft_qwen9_h20_v1.json')),
        'training_rows': q9_launch.get('training_rows'),
        'latest': {k: q9_metrics[-1].get(k) for k in ['step', 'loss', 'supervised_tokens', 'dataset_passes']} if q9_metrics else {},
        'nonzero_update_verified': read(base / 'runs/core_sft_qwen9_v1/train/gradient_check.json').get('first_step_nonzero_grad') is True,
        'curve': [[q9_metrics[i]['supervised_tokens'], sum(r['loss'] for r in q9_metrics[max(0, i-29):i+1]) / len(q9_metrics[max(0, i-29):i+1])]
                  for i in sorted(set([*range(0, len(q9_metrics), 10), len(q9_metrics)-1])) if i >= 0],
    }
    core['qwen9_budget']['training_started'] = bool(q9_metrics)
    core['parallel_checkpoint_evaluations'] = []
    for manifest in (base / 'runs/editval_parallel_v1').glob('*/attempt_*/inputs/manifest.json'):
        partition = read(manifest)
        directory = manifest.parent.parent
        ready = read(directory / 'generated/model_ready.json')
        core['parallel_checkpoint_evaluations'].append({'name': manifest.parents[2].name,
            'gpu': partition.get('gpu'), 'scheduled': partition.get('scheduled'),
            'worker_job_id': partition.get('worker_job_id'),
            'worker_hardware': partition.get('worker_hardware'),
            'recorded': len(list((directory / 'generated/cases').glob('*/result.json'))),
            'model_loaded': bool(ready), 'lifecycle': public_lifecycle(read(directory / 'worker_lifecycle.json'))})
    policy = read(ROOT / 'TRAINING_POLICY.json')
    core['training_policy'] = {k: policy.get(k) for k in ['lora_epoch_limit', 'allow_lora_continuation',
        'allow_rl', 'full_sft_27b_authorized', 'full_sft_planned_epochs', 'preserve_lora_epoch1']}
    if policy.get('preserve_lora_epoch1'):
        # Older distributed continuation is history, never the active one-epoch
        # comparison. Its curve cannot silently replace the retained baseline.
        retained = [r for r in new_metrics if (r.get('dataset_passes') or 0) <= 1.000001]
        core['long_sft'].update(phase='retained_lora_epoch1', planned_epochs=1,
            latest={k: retained[-1].get(k) for k in ['step','loss','supervised_tokens','dataset_passes']} if retained else {},
            curve=[[retained[i]['supervised_tokens'], sum(r['loss'] for r in retained[max(0,i-29):i+1])/len(retained[max(0,i-29):i+1])]
                   for i in sorted(set([*range(0,len(retained),10),len(retained)-1])) if i >= 0])
        core['qwen9_long_sft']['phase'] = 'retained_lora_epoch1'
        core['eight_gpu_sft']['active_training'] = False
    full_pointer = read(base / 'runs/current_full_sft27_training.json')
    rl_spec=importlib.util.spec_from_file_location('full_rl_dashboard',Path(__file__).with_name('full_rl_dashboard.py'))
    rl_module=importlib.util.module_from_spec(rl_spec);rl_spec.loader.exec_module(rl_module)
    core['full_rl27']=rl_module.collect(base)
    qwen4_spec=importlib.util.spec_from_file_location('qwen4_dashboard',Path(__file__).with_name('qwen4_dashboard.py'))
    qwen4_module=importlib.util.module_from_spec(qwen4_spec);qwen4_spec.loader.exec_module(qwen4_module)
    core['qwen4']=qwen4_module.collect(base)
    full_name = full_pointer.get('run_name', 'full_sft27_native_fsdp8_v1')
    full_dir = base / 'runs' / full_name / 'train'
    sources = full_sft_sources(base, full_pointer)
    parent_name = full_pointer.get('resumed_from_run')
    own_metrics = lines(full_dir / 'metrics.jsonl')
    full_metrics = [row for _, folder in sources for row in lines(folder / 'metrics.jsonl')]
    full_ready = [read(p) for p in full_dir.glob('model_ready_rank*.json')]
    full_gradient = read(full_dir / 'gradient_check.json')
    full_lifecycle = public_lifecycle(read(base / 'runs' / (full_name + '.json')))
    user_stop = full_sft_stop_verification(full_dir, full_name, full_pointer, policy,
        full_lifecycle, own_metrics[-1] if own_metrics else {})
    full_checkpoints = sorted((p for _, folder in sources for p in folder.glob('checkpoint-*') if p.is_dir()),
                              key=lambda p:int(p.name.split('-')[-1]))
    core['full_sft27'] = {'run_name':full_name, 'priority':'highest', 'gpu_count':8,
        'planned_epochs':policy.get('full_sft_planned_epochs',1), 'training_rows':20120,
        'resumed_from_run':parent_name, 'resume_step':full_pointer.get('resume_step'),
        'continuation_updates':len(own_metrics),
        'phase':('stopped_immediately_by_user' if user_stop.get('reason')=='immediate_user_stop_selected_sft1' else 'stopped_after_requested_epochs') if user_stop['verified'] else
                'failed' if full_lifecycle.get('status')=='failed' else
                'complete' if read(full_dir/'summary.json').get('completed') is True else
                'training' if own_metrics and full_gradient.get('nonzero_update') else
                'loading' if full_ready or full_lifecycle.get('status')=='running' else 'not_started',
        'lifecycle':full_lifecycle, 'loaded_ranks':len(full_ready),
        'user_stop_verification':user_stop,
        'original_lr_schedule_epochs':full_pointer.get('original_lr_schedule_epochs'),
        'nonzero_update_verified':full_gradient.get('nonzero_update') is True,
        'vision_update_verified':full_gradient.get('includes_vision') is True,
        'resume_verified':{k:v for k,v in read(full_dir/'resume_verified.json').items() if k!='resumed_from'},
        'latest':{k:full_metrics[-1].get(k) for k in ['step','loss','supervised_tokens','dataset_passes','global_batch']} if full_metrics else {},
        'curve':[[full_metrics[i]['supervised_tokens'],sum(r['loss'] for r in full_metrics[max(0,i-29):i+1])/len(full_metrics[max(0,i-29):i+1])]
                 for i in sorted(set([*range(0,len(full_metrics),10),len(full_metrics)-1])) if i>=0],
        'checkpoints':[read(p/'checkpoint_complete.json') for p in full_checkpoints],
        'checkpoint_exports':[{'step':int(folder.name.split('-')[-1]),
            'complete':bool(read(folder/'checkpoint_complete.json')),
            'state':'complete' if read(folder/'checkpoint_complete.json') else
                    'aborted' if full_lifecycle.get('status')=='failed' else 'writing',
            'written_weight_shards':len(list(folder.glob('model-*-of-*.safetensors')))}
            for folder in full_checkpoints]}
    core['vllm_evaluations'] = []
    validation_file = base/'inputs/editval200_v1/tasks.jsonl'
    validation_sha = hashlib.sha256(validation_file.read_bytes()).hexdigest() if validation_file.exists() else None
    validation_tasks = lines(validation_file)
    for folder in sorted((base/'runs/editval200_v1').glob('SFT-*-vllm*')):
        identity = read(folder/'eval_run.json'); generation = read(folder/'generation_summary.json')
        source = read(folder/'checkpoint_source.json')
        configured_scores=Path(full_pointer.get('scorer_output',str(base/'runs/paper_checkpoint_scores_v3')))/'editval'/folder.name
        score_folder=configured_scores if configured_scores.exists() else base/'runs/paper_checkpoint_scores_v3/editval'/folder.name
        grades = [read(p) for p in score_folder.glob('*.json')]
        core['vllm_evaluations'].append({'name':folder.name,'engine':'vllm','scheduled':identity.get('scheduled',200),
            'generated':generation.get('recorded',0),'generation_complete':generation.get('complete') is True,
            'step':source.get('step'),'dataset_passes':source.get('dataset_passes'),
            'answers_saved':len(list((folder/'cases').glob('*/visible_answer.txt'))),
            'calls_started':len(list((folder/'cases').glob('*/call_started.json'))),
            'quality_judged':sum(row.get('status')=='judged' for row in grades),
            'model_loaded':bool(read(folder/'model_ready.json')),
            'parallel_gpus':generation.get('parallel_gpus',1),
            'parallel_loaded':sum(bool(read(p)) for p in folder.glob('parallel_shards/gpu*/generated/model_ready.json'))})
        case_ids = identity.get('case_ids', [])
        if (any(name in folder.name and source.get('checkpoint')==str(folder_dir/f"checkpoint-{source.get('step')}")
                for name, folder_dir in sources)
                and len(case_ids)==len(set(case_ids))==200
                and identity.get('tasks_sha256')==validation_sha
                and source.get('training_data_sha256')==policy.get('comparison_data_sha256')
                and source.get('method')=='full_parameter_sft'
                and identity.get('model')==source.get('checkpoint')
                and source.get('checkpoint')==str(full_dir/f"checkpoint-{source.get('step')}")):
            verified = read(folder/'verified_final_evaluation.json')
            if (verified.get('final_comparison_ready') is True and verified.get('completed')==200
                    and verified.get('tasks_sha256')==validation_sha):
                continue
            rows = [row for row in grades if row]
            if (any(row.get('case_id') not in case_ids or row.get('model')!=folder.name for row in rows)
                    or len(rows)!=len({row['case_id'] for row in rows})):
                continue
            if {task['id'] for task in validation_tasks} != set(case_ids):
                continue
            classify = frozen_checkpoint_classifier(base, full_pointer['commit_sha'])
            counts = checkpoint_verdict_counts(validation_tasks, folder, rows, classify)
            live = {'name':folder.name,'scheduled':200, **counts,
                'tasks_sha256':validation_sha, **{k:source.get(k) for k in
                ['step','dataset_passes','training_rows','training_data_sha256']}}
            core['checkpoint_quality'] = [row for row in core['checkpoint_quality'] if row.get('name')!=folder.name]
            core['checkpoint_quality'].append(live)
    core['historical_sft_references'] = [row for row in core['references'] if row['name']=='Qwen-Pixel-SFT-27B']
    core['references'] = [row for row in core['references'] if row['name']!='Qwen-Pixel-SFT-27B']
    retained_eval = base/'runs/editval200_v1/SFT-Qwen3.8-27B-core_sft_full_v3-e1.00-step10060-vllm032-v1'
    final = read(retained_eval/'verified_final_evaluation.json')
    if final.get('final_comparison_ready') and final.get('completed')==200:
        core['references'].append({'name':'27B LoRA · 1 epoch（当前对照，vLLM）','summary':final,'ready':True})
    full_quality = [row for row in core['checkpoint_quality']
                    if any(name in row.get('name','') for name, _ in sources)
                    and row.get('training_data_sha256') == policy.get('comparison_data_sha256')]
    if full_quality:
        latest_full = max(full_quality, key=lambda row:row.get('step') or 0)
        core['references'].append({'name':f"27B 全量 · step {latest_full['step']}（vLLM）",
            'summary':latest_full, 'ready':latest_full.get('final_comparison_ready') is True})
    else:
        core['references'].append({'name':'27B 全量 · 尚无完成评测','summary':{
            'completed':0,'judged':None,'method_failures':None,'image_pass':None,
            'overall_pass_rate':None},'ready':False})
    return {'checked': dt.datetime.now(dt.timezone.utc).isoformat(), 'sft': sft, 'ratios': ratios,
            'rl_runs': rl_runs, 'deterministic': deterministic, 'legacy_rl': legacy, 'rgb': rgb,
            'core': core,
            'evaluation_scope': '历史官方 MagicBrush dev64 + 自建图像 judge；不是五套 benchmark 最终成绩',
            'formal_five_suite_SFT_RL_results': 'pending'}


def curve_svg(rows):
    colors = ['#94ccff', '#b8ed94', '#8d9cad', '#c0a9ff']
    points = [p for row in rows for p in row['curve']]
    if not points:
        return '<p class="muted">尚无训练曲线产物。</p>'
    xmin, xmax = 0, max(p[0] for p in points)
    ymin, ymax = min(p[1] for p in points), max(p[1] for p in points)
    padding = max(.03, (ymax-ymin)*.1)
    ymin, ymax = max(0, ymin-padding), ymax+padding
    x = lambda value: 50 + value/max(1, xmax)*590
    y = lambda value: 205 - (value-ymin)/max(.01, ymax-ymin)*175
    parts = ['<svg viewBox="0 0 670 245" class="training-curve" role="img" aria-label="真实训练 loss 随回答 token 变化">']
    for i in range(5):
        value = ymin+(ymax-ymin)*i/4; py = y(value)
        parts.append(f'<line x1="50" y1="{py:.1f}" x2="640" y2="{py:.1f}" stroke="#2b3745"/><text x="5" y="{py+4:.1f}" fill="#a0adbc" font-size="10">{value:.2f}</text>')
        xv = xmax*i/4
        parts.append(f'<text x="{x(xv):.1f}" y="228" text-anchor="middle" fill="#a0adbc" font-size="10">{xv/1e6:.2f}M</text>')
    for i, row in enumerate(rows):
        coordinates = ' '.join(f'{x(p[0]):.1f},{y(p[1]):.1f}' for p in row['curve'])
        dash = ' stroke-dasharray="5 4"' if 'seed43' in row['id'] else ''
        parts.append(f'<polyline points="{coordinates}" fill="none" stroke="{colors[i%4]}" stroke-width="2"{dash}><title>{html.escape(row["name"])}</title></polyline>')
    parts.append('</svg><div class="legend" style="flex-wrap:wrap">')
    for i, row in enumerate(rows):
        parts.append(f'<span><i style="background:{colors[i%4]}"></i>{html.escape(row["name"])}</span>')
    return ''.join(parts)+'</div>'


def render_archive(evidence):
    esc = html.escape
    number = lambda n: f'{n:,}' if isinstance(n, (int, float)) else '—'
    ev_text = lambda e, key: f'{e[key]}/{e["tasks"]}' if e and e.get(key) is not None else '未完成'
    out = ['<section id="training"><div class="section-head"><h2>实际训练实验与结果</h2><p>历史产物已回读 · 正式五套评测的训练后结果待完成</p></div><div class="grid2">']
    for row in evidence['sft'][:2]:
        ev = row['evaluation']; rate = 100*ev['judge_pass']/ev['tasks'] if ev else 0
        out.append(f'<article class="panel"><span class="badge">历史 SFT · dev64</span><h3 style="margin:14px 0">{esc(row["name"])}</h3><div class="number">{rate:.1f}%</div><p class="small muted">图像 judge {ev_text(ev,"judge_pass")} · 代码执行 {ev_text(ev,"executed")}<br>{number(row["dataset_rows"])} 行 · {number(row["assistant_tokens"])} 回答 tokens · {number(row["step"])} 步</p></article>')
    out.append('</div><p class="note">两组使用约 800 万回答 token 预算，混合组在本次 dev64 中多通过 3 题。数据数量与组成也不同，seed 43 未完成完整评测，尚不能将差异归因为稳定 TI 收益。</p>')
    out.append('<div class="scroll"><table><thead><tr><th>训练设置</th><th>模型 / 数据行数</th><th>步骤 / 回答 tokens</th><th>最后一步 loss</th><th>dev 图像通过</th><th>检查点产物</th></tr></thead><tbody>')
    for row in evidence['sft']+evidence['ratios']:
        loss = f'{row["last_loss"]:.4f}' if row['last_loss'] is not None else '—'
        checkpoint = 'adapter 已保留' if row['checkpoint_present'] else '未发现 adapter；曲线保留'
        out.append(f'<tr><td>{esc(row["name"])}</td><td>{esc(row["model"])}<br><span class="muted">{number(row["dataset_rows"])} 行</span></td><td>{number(row["step"])} 步<br>{number(row["assistant_tokens"])} / {number(row["budget"])}</td><td>{loss}</td><td>{ev_text(row["evaluation"],"judge_pass")}</td><td>{checkpoint}</td></tr>')
    out.append('</tbody></table></div><div class="grid2" style="margin-top:18px"><section class="panel"><div class="panel-title"><h3>8M token SFT 对照：训练 loss</h3></div>')
    out.append(curve_svg(evidence['sft']))
    out.append('<p class="small muted">横轴为实际回答 tokens；纵轴为最近 30 步平均 loss。不同训练数据的 loss 只用于观察训练过程。</p></section><section class="panel"><div class="panel-title"><h3>1M token TI 配比：训练 loss</h3></div>')
    out.append(curve_svg(evidence['ratios']))
    out.append('<p class="small muted">三个配置均覆盖 256 个配对任务，以 TI 答案替换部分 RFT 答案。</p></section></div>')
    out.append('<details class="panel" id="training-config" style="margin-top:18px"><summary>实际训练参数与验证范围</summary><p class="small muted">Qwen3.8-27B · LoRA rank 16 / alpha 32 · 初始学习率 2e-5 · gradient accumulation 2 · 最大序列长度 8192 · 图像上限 262,144 pixels · assistant-only loss。两份 seed 42 adapter 的非零梯度和权重变化已有记录。seed 43 只保存了训练曲线，完整评测缺失。上述结果使用历史 MagicBrush dev64 与自建图像 judge。</p></details></section>')
    out.append('<section id="ablations"><div class="section-head"><h2>已做的消融：TI 数据配比</h2><p>同一批 256 个配对任务 · 100 万回答 tokens</p></div><div class="scroll"><table><thead><tr><th>TI 样本行数占比</th><th>实际 TI token 占比</th><th>代码执行 / 64</th><th>图像 judge / 64</th></tr></thead><tbody>')
    for row in evidence['ratios']:
        frac = f'{100*row["ti_token_fraction"]:.1f}%' if row['ti_token_fraction'] is not None else '未知'
        out.append(f'<tr><td>{100*row["ti_row_fraction"]:.0f}%</td><td>{frac}</td><td>{ev_text(row["evaluation"],"executed")}</td><td>{ev_text(row["evaluation"],"judge_pass")}</td></tr>')
    out.append('</tbody></table></div><p class="note amber">本次短预算对照中，增加 TI 没有改善 dev64。该历史实验含已停用的 InstructPix2Pix 来源，且只评估 RFT/TI 都成功的配对任务；最终配比需在新筛选数据上重新验证。</p></section>')
    out.append('<section id="rl-results"><div class="section-head"><h2>RL：真实更新与前后评测</h2><p>两次 GRPO smoke · 每次 3 个 optimizer updates</p></div><div class="scroll"><table><thead><tr><th>固定数值设置下的比较</th><th>解析 / 64</th><th>代码执行 / 64</th><th>图像 judge / 64</th></tr></thead><tbody>')
    for row in evidence['deterministic']:
        ev = row['evaluation']
        out.append(f'<tr><td>{esc(row["name"])}</td><td>{ev_text(ev,"parsed")}</td><td>{ev_text(ev,"executed")}</td><td>{ev_text(ev,"judge_pass")}</td></tr>')
    out.append('</tbody></table></div><p class="note">固定数值设置的复测中，SFT 起点 11/64，两次 RL smoke 均为 10/64。目前证据支持训练环完成真实更新，尚未显示稳定的 RL 质量提升。</p><div class="grid2">')
    for row in evidence['rl_runs']:
        out.append(f'<article class="panel"><span class="badge">RL seed {row["seed"]}</span><h3 style="margin:14px 0">{row["updates"]} 次真实更新</h3><p class="small muted">{row["groups"]} 组，每组 {row["group_size"]} 个样本 · 学习率 {row["lr"]} · KL 系数 {row["beta"]}<br>输出上限 {row["max_new_tokens"]} tokens · 冻结 reference 保持不变：{row["reference_unchanged"]}<br>最终 adapter：{"已保留" if row["checkpoint_present"] else "未发现文件"}</p></article>')
    legacy = evidence['legacy_rl']
    out.append(f'</div><details class="panel" id="legacy-rl" style="margin-top:18px"><summary>旧 greedy 推理的前后结果</summary><p class="small muted">严格对齐 {legacy["tasks"]} 个任务；旧测量为 SFT {legacy["pre_pass"]}/64 → RL {legacy["post_pass"]}/64，新增成功 {legacy.get("gained",0)} 个、丢失成功 {legacy.get("lost",0)} 个。这与固定数值复测差异较大，两次 smoke 的训练采样预算也不同，应保留全部结果并以复测为准分析稳定性。</p></details></section>')
    rgb = evidence['rgb']
    out.append('<section id="rgb-ablation"><div class="section-head"><h2>输入方式探索：额外 RGB 有增益吗？</h2><p>GPT-6.1-Sol · 128×128 配对验证集 · 64 题</p></div><div class="scroll"><table><thead><tr><th>输入</th><th>代码执行</th><th>图像 judge</th><th>平均报告输入 tokens</th><th>平均报告输出 tokens</th></tr></thead><tbody>')
    for name, title in [('image_only', 'Image only'), ('image_rgb', 'Image + RGB')]:
        row = rgb.get('modes', {}).get(name, {})
        out.append(f'<tr><td>{title}</td><td>{row.get("executed","—")}/64</td><td>{row.get("passed","—")}/64</td><td>{row.get("mean_input_tokens",0):,.1f}</td><td>{row.get("mean_output_tokens",0):,.1f}</td></tr>')
    out.append(f'</tbody></table></div><p class="note">净差 {rgb.get("net_gain_pp",0):.2f} 个百分点；配对 bootstrap 95% CI {rgb.get("paired_bootstrap_95ci_pp")}，McNemar p={rgb.get("mcnemar_exact_p",0):.3f}。目前未显示统计显著增益。该探索集包含 8 条中文样本，与当前纯英文主线分开报告；token 为 API 报告值。</p></section>')
    return ''.join(out)


def render(evidence):
    esc = html.escape
    core = evidence['core']
    manifest = core['validation']
    prep = '已冻结：100 MagicBrush dev + 100 Emu Edit validation' if manifest else '官方验证数据准备中；评测等待冻结清单'
    out = ['<section id="training"><div class="section-head"><h2>SFT：loss 与编辑效果的趋势</h2><p>训练曝光量 → checkpoint → 同一验证集效果</p></div>']
    out.append('<div class="grid2"><article class="panel"><h3>当前完整数据：训练 loss</h3>')
    long = core['long_sft']
    if long.get('curve'):
        curves = [{'id':long['run_name'],'name':'27B · 完整合格数据 · seed 42','curve':long['curve']}]
        q9 = core.get('qwen9_long_sft', {})
        if q9.get('curve'):
            curves.append({'id':'core_sft_qwen9_v1','name':'9B · 相同监督 · seed 42','curve':q9['curve']})
        out.append(curve_svg(curves))
    else:
        out.append('<p class="muted">等待首个真实 optimizer step；历史曲线在归档中。</p>')
    out.append('<p class="small muted">横轴为实际 assistant tokens，纵轴为最近 30 步平均 loss。计划完整两轮；编辑质量由相同验证集测量，初期 loss 不能单独证明效果改善。</p></article><article class="panel"><h3>Checkpoint 编辑效果</h3><p class="note">新的学习曲线以 EditVal-200 为统一验证集，在 0.25 / 0.5 / 1 / 2 轮实际数据曝光附近测量；GPT-6.1-Sol 与 Qwen-Image 使用同一任务清单作 reference。</p>')
    points = core['checkpoint_quality']
    if points:
        out.append('<table><tr><th>Checkpoint / 曝光轮次</th><th>已保存 / 200</th><th>图像已评分</th><th>响应/程序失败 / 执行预算失败</th><th>严格通过 / 完整集</th></tr>')
        for p in points:
            rate = p.get('overall_pass_rate')
            outcome = f'{p.get("image_pass",0)} / 200 · {100*rate:.1f}%' if rate is not None else f'{p.get("image_pass",0)} 个已通过 · 待完整评分'
            out.append(f'<tr><td>{esc(p.get("name", ""))}<br>{p.get("dataset_passes","待核验")} 轮</td><td>{p.get("recorded",0)} / 200</td><td>{p.get("judged",0)}</td><td>{p.get("method_failures",0)} / {p.get("execution_budget_failures",0)}</td><td>{outcome}</td></tr>')
        out.append('</table>')
    else:
        out.append('<p class="small muted">新 checkpoint 曲线尚无完成测量。旧训练仅保留最终 seed 42 adapter，无法补测已缺失的中间 checkpoint。</p>')
    out.append('</article></div>')
    for parallel in core.get('parallel_checkpoint_evaluations', []):
        phase = '模型已加载' if parallel['model_loaded'] else '等待模型加载'
        hardware = (parallel.get('worker_hardware') or '').strip()
        host = (esc(hardware) + ' · ') if hardware else ''
        out.append(f'<p class="small muted">并行验证 · {host}GPU {parallel["gpu"]} · {esc(phase)} · 实际保存 {parallel["recorded"]} / {parallel["scheduled"]} 题。与其他分片任务不相交；分配记录不计作模型回答，代码、预算和 decoder 保持一致；跨硬件结果不承诺逐位相同。</p>')
    audit=core['training_data_audit'];progress=audit['progress'];state=audit['lifecycle'].get('status','未启动')
    out.append(f'<p class="note">长 SFT 数据准备：{esc(state)}；当前审查输入 {progress.get("input_rows","待核验")} 行。逐行检查测试隔离、模型预算与确定性复跑，冻结前不计为已训练。原始库存完整保留。</p>')
    long=core['long_sft']
    out.append(f'<p class="small muted">长训练阶段：{esc(long["phase"])}；实际训练 step：{long["latest"].get("step","尚未开始")}。检查点评测使用独立 GPU，图像统一在 CPU 侧评分。</p>')
    next_data = core.get('next_training_data', {})
    if next_data:
        out.append(f'<p class="note">下一版可训练数据已冻结 {next_data["training_rows"]:,} 条，其中新增最终审核合格 {next_data["added_rows"]:,} 条。当前学习曲线继续使用原 {next_data["base_training_rows"]:,} 条；下一版尚未用于模型训练。</p>')
    budget = core.get('qwen9_budget', {})
    if budget.get('lifecycle'):
        progress = budget.get('progress', {})
        q9 = core.get('qwen9_long_sft', {})
        phase = f'实际训练 step {q9["latest"]["step"]}，非零更新{"已核验" if q9.get("nonzero_update_verified") else "待核验"}' if q9.get('latest') else '等待模型加载及首个实际 optimizer step'
        out.append(f'<p class="small muted">9B 实际 processor 预算审核：{esc(budget["lifecycle"].get("status", "未启动"))}；已审核 {progress.get("processed", progress.get("input_rows", "等待首批"))} 条，首例编码{ "已通过" if budget.get("first_example_encoded") else "待核验" }。9B 长训练：{esc(phase)}。</p>')
    out.append('</section>')
    out.append(f'<section id="editval"><div class="section-head"><h2>EditVal-200：学生距离 baseline 多远？</h2><p>{prep}</p></div><div class="scroll"><table><thead><tr><th>模型</th><th>已记录 / 200</th><th>已评分</th><th>响应/程序失败 / 执行预算失败</th><th>严格通过</th><th>完整集通过率</th></tr></thead><tbody>')
    for item in core['references']:
        s = item['summary']; rate = s.get('overall_pass_rate')
        out.append(f'<tr><td>{esc(item["name"])}</td><td>{s.get("recorded",0)} / 200</td><td>{s.get("judged",0)}</td><td>{s.get("method_failures",0)} / {s.get("execution_budget_failures",0)}</td><td>{s.get("image_pass",0) if s else "待测"}</td><td>{f"{100*rate:.1f}%" if rate is not None else "待完整评分"}</td></tr>')
    out.append('</tbody></table></div><p class="note">相同 source bytes 与原始英文指令，一次 completion / 一张输出，无修复或 best-of-K。程序模型固定 source-first 和 6144 token 上限；图像模型固定 40 步与 seed 42。服务内部图像预处理与 reasoning 预算另行记录。四维 image judge 用于验证集选择，五套 test 的官方指标另表报告。</p>')
    out.append('<p class="note">执行预算失败须有完整回答、原代码/原图/原结果哈希，以及唯一同代码60秒重放的超时证据；单列为协议失败，不填图像质量分。未核验执行故障、服务未答与缺judge继续保持待确认。</p>')
    if not core['new_judge_scores']:
        out.append('<p class="note amber">评分修复中：已发现部分 GPT-5.5 Modelhub 下线错误，以及原生输出尺寸与原图不同造成的差分检查失败。保留已生成输出，新评测画布对齐与可用 judge 的检查通过后统一补评分；当前待评分不能当作模型失败，新旧 judge 结果分开。</p>')
    else:
        out.append(f'<p class="small muted">统一补评分协议：{esc(core["new_judge_scores"].get("judge_protocol",""))}；原始输出保留，必要时只在评分阶段将输出对齐到原图画布。</p>')
    out.append('</section>')
    out.append('<section id="rl-results"><div class="section-head"><h2>RL：是否提高编辑效果？</h2><p>同一 SFT 起点 · SFT → RL 对比 continued-SFT</p></div><div class="grid2"><article class="panel"><h3>当前结论：尚无稳定增益</h3><p>两次历史 smoke 各 3 次真实 optimizer updates。在旧 64 题的固定推理复测中，SFT 11/64 → RL 10/64；只能证明训练更新能运行。</p></article><article class="panel"><h3>正式验证计划</h3><p>先跑 50 次真实更新，在 0 / 10 / 25 / 50 次更新测 EditVal；验证有改善且无明显退化后再扩至 100 / 200。记录奖励分布、零方差组、KL 和实际更新数，并用同起点的 continued-SFT 判断 RL 的额外收益。</p></article></div>')
    smoke = core.get('rl_engineering', {})
    if smoke.get('lifecycle'):
        state = smoke['lifecycle'].get('status', '待核验')
        loaded = '模型已加载' if smoke.get('model_loaded') else '模型加载尚未证实'
        out.append(f'<article class="panel" style="margin-top:18px"><h3>当前 SFT 输入契约：critic-connected 工程 smoke</h3><p>{esc(state)} · {loaded} · {smoke.get("tasks", "待核验")} 条受保护训练样本 · 已保存 {smoke.get("saved_completions", 0)} 个采样答案 · {smoke.get("image_judged", 0)} 个真实图像评分 · {smoke.get("optimizer_updates", 0)} 次真实更新 / 目标 1 次。</p><p class="small muted">使用已保存的 0.25 轮 adapter 检查采样、执行、critic 与梯度。每组 4 次采样、最多 4 组；未判保持缺失，零方差组不制造优势。首次依赖导入失败回执保留，已补齐训练 runtime 变量。工程 smoke 不代表正式 RL50 已启动，也不用于选择正式起点或证明质量收益。</p></article>')
    out.append('</section>')
    archive = render_archive(evidence)
    for old, new in [('training','archive-training'),('rl-results','archive-rl'),('ablations','archive-ablations'),('rgb-ablation','archive-rgb')]:
        archive = archive.replace(f'id="{old}"', f'id="{new}"')
    out.append('<details class="panel" style="margin-top:24px"><summary>历史探索归档：配比、RGB、旧验证与参数明细</summary>'+archive+'</details>')
    return ''.join(out)
