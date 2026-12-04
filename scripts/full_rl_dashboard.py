"""Public full-RL status from actual canary, update events and verified evaluations."""
import json
from pathlib import Path


def read(path):
    try:return json.loads(Path(path).read_text())
    except FileNotFoundError:return {}


def collect(base):
    base=Path(base);runs=base/'runs';plan=read(runs/'FULL_RL27_PHASE_PLAN_20261203.json')
    name=plan.get('run_name','full_rl27_native_fsdp8_v1');folder=runs/name/'train'
    if not folder.resolve().is_relative_to(runs.resolve()):raise ValueError('RL run path leaves the campaign')
    lifecycle=read(runs/plan.get('trainer_lifecycle',name+'.json'));state=read(folder/'state.json');gradient=read(folder/'gradient_check.json')
    ready=[read(p) for p in folder.glob('model_ready_rank*.json')]
    events=[read(p) for p in (folder/'optimizer_events').glob('*.json')]
    observed=max([e.get('optimizer_updates',0) for e in events]+[state.get('optimizer_updates',0)])
    verified=(len(ready)==8 and all(r.get('method')=='full_parameter_grpo'
              and r.get('all_parameters_trainable') is True and r.get('initialized_from_adapter') is False
              and r.get('trainable_parameters')==27356728560 and r.get('world_size')==8 for r in ready)
              and gradient.get('nonzero_update') is True
              and gradient.get('includes_vision') is True and gradient.get('reference_unchanged') is True
              and gradient.get('all_parameters_trainable') is True
              and gradient.get('trainable_parameters')==27356728560)
    phase='failed' if lifecycle.get('status')=='failed' else 'training' if verified and lifecycle.get('status')=='running' else (
        'updates_observed_process_not_running' if verified else 'canary_unverified' if observed else
        'loading' if ready or lifecycle.get('status')=='running' else 'waiting_reward_diagnostic')
    diagnostic_life=read(runs/plan.get('reward_diagnostic_lifecycle','full_rl27_diagnostic_sft1_v1.json'))
    diagnostic_dir=runs/'full_rl27_diagnostic_sft1_v1'
    diagnostic_summary=read(diagnostic_dir/'summary.json')
    diagnostic_handoff=read(diagnostic_dir/'activation_receipt.json')
    handoff=(diagnostic_handoff.get('status')=='stopped_after_sufficient_reward_groups'
             and diagnostic_handoff.get('all_diagnostic_processes_stopped') is True
             and diagnostic_life.get('exit_code')==diagnostic_handoff.get('raw_worker_exit_code')==-15)
    if not observed and not ready and lifecycle.get('status')!='failed':
        if diagnostic_life.get('status')=='running':phase='reward_diagnostic'
        elif handoff:
            if lifecycle.get('status')!='running':phase='reward_handoff_ready'
        elif diagnostic_life.get('status')=='failed':phase='reward_diagnostic_failed'
    diagnostic={'status':diagnostic_life.get('status'),
        'model_loaded':bool(read(diagnostic_dir/'model_ready.json')),
        'completed_groups':diagnostic_summary.get('groups_complete'),
        'scheduled_groups':16,'eligible_groups':diagnostic_summary.get('groups_with_nonzero_variance'),
        'pending_groups':diagnostic_summary.get('pending_groups')}
    complete=read(folder/'summary.json')
    if complete.get('completed') is True and complete.get('optimizer_updates')==100 and verified:phase='updates_complete'
    # A stopped resource cannot keep training even when the killed supervisor
    # did not get a chance to replace its last "running" lifecycle record.
    gpu=read(runs/'current_gpu_evidence.json')
    resource=next((j for j in gpu.get('jobs',[]) if
        gpu.get('run_name')==name and j.get('job_id')==plan.get('training_job')
        and j.get('control_plane')=='cn' and j.get('status_is_current_query') is True),{})
    if resource.get('status') in ('stopped','failed') and phase!='updates_complete':
        phase='interrupted'
    if plan.get('status')=='paused_by_user':
        phase='paused_by_user'
    metrics=[]
    path=folder/'metrics.jsonl'
    if path.exists():
        text=path.read_text();lines=text.splitlines() if text.endswith('\n') else text.splitlines()[:-1]
        metrics=[json.loads(l) for l in lines if l.strip()]
    rewards=[read(p) for p in sorted((folder/'reward_events').glob('*.json'))]
    complete_rewards=[r for r in rewards if r.get('reward_mean') is not None]
    reward_totals={'candidates':sum(r.get('sampled_candidates',0) for r in complete_rewards),
        'format_passes':sum(r.get('format_passes',0) for r in complete_rewards),
        'valid_outputs':sum(r.get('valid_output_count',0) for r in complete_rewards),
        'strict_successes':sum(r.get('strict_successes',0) for r in complete_rewards)}
    reward_totals['reward_mean']=(sum(r['reward_mean']*r.get('sampled_candidates',0)
        for r in complete_rewards)/reward_totals['candidates'] if reward_totals['candidates'] else None)
    evaluations=[]
    for directory in sorted((runs/'editval200_v1').glob('RL-*')):
        source=read(directory/'checkpoint_source.json')
        if (source.get('method')!='full_parameter_grpo'
                or Path(source.get('checkpoint','')).parent!=folder):continue
        identity=read(directory/'eval_run.json');generation=read(directory/'generation_summary.json')
        final=read(directory/'verified_final_evaluation.json')
        evaluations.append({'name':directory.name,'optimizer_updates':source.get('optimizer_updates'),
            'scheduled':identity.get('scheduled',200),'generated':generation.get('recorded',0),
            'model_loaded':bool(read(directory/'model_ready.json')),
            'generation_complete':generation.get('complete') is True,
            'completed':final.get('completed'),'image_pass':final.get('image_pass'),
            'overall_pass_rate':final.get('overall_pass_rate') if final.get('final_comparison_ready') else None,
            'final_comparison_ready':final.get('final_comparison_ready') is True})
    return {'run_name':name,'method':'full_parameter_grpo','phase':phase,'planned_updates':100,
        'training_job':plan.get('training_job','311e73228b27bad7'),
        'resource_status':resource.get('status'),'resource_completed_at':resource.get('completed_at'),
        'active_training_gpus':gpu.get('active_training_gpus'),
        'latest_synced_policy_version':plan.get('latest_synced_policy_version'),
        'reward_totals':reward_totals,
        'monitor_reward_only':plan.get('monitor_reward_only') is True,
        'evaluation_enabled':plan.get('evaluation_enabled') is True,
        'runtime_code_commit':plan.get('runtime_code_commit'),'diagnostic':diagnostic,'source_step':plan.get('source_step'),
        'observed_optimizer_updates':observed,'verified_full_update_canary':verified,'started':verified,
        'loaded_ranks':len(ready),'reference_frozen_verified':gradient.get('reference_unchanged') is True,
        'reward_weights':plan.get('reward_weights',{}),'group_size':8,'sampling_temperature':.8,
        'latest':{k:metrics[-1].get(k) for k in ['optimizer_updates','group','reward_mean','reward_std','mean_token_kl',
            'clipped_token_fraction','grad_norm','updated']} if metrics else {},
        'skipped_groups':sum(m.get('updated') is False for m in metrics),
        'reward_curve':[[m['optimizer_updates'],m['reward_mean']] for m in metrics if m.get('updated') and m.get('reward_mean') is not None],
        'sampled_reward_groups':len(rewards),'complete_reward_groups':len(complete_rewards),
        'pending_reward_groups':sum(r.get('pending_samples',0)>0 for r in rewards),
        'latest_reward':{k:complete_rewards[-1].get(k) for k in
            ['group','policy_version','reward_mean','reward_std','mean_format_reward',
             'mean_execution_reward','mean_effect_reward','mean_strict_success_reward',
             'format_passes','valid_output_count','strict_successes','recorded_at']} if complete_rewards else {},
        'rollout_reward_curve':[[r['group']+1,r['reward_mean']] for r in complete_rewards],
        'reward_component_curves':{key:[[r['group']+1,r[key]] for r in complete_rewards if r.get(key) is not None]
            for key in ['mean_format_reward','mean_execution_reward','mean_effect_reward','mean_strict_success_reward']},
        'diagnostic_reward_curve':[[g['group']+1,g['reward_mean']] for g in diagnostic_summary.get('groups',[])
            if g.get('reward_mean') is not None],
        'diagnostic_handoff':handoff,
        'evaluations':evaluations,'lifecycle':{k:lifecycle[k] for k in ['status','exit_code','started_at','ended_at'] if k in lifecycle}}
