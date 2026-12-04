"""Public Qwen4 progress, with no model calls and no private paths."""
import json
from pathlib import Path


def read(path):
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return {}


def collect(base):
    runs = Path(base) / 'runs'
    plan = read(runs / 'QWEN4_PHASE_PLAN_20261204.json')
    if not plan:
        return {}
    model = runs / plan['model_directory']
    shards = list(model.glob('model-*.safetensors'))
    download = read(runs / plan['download_runtime'] / 'download_state.json')
    setup = read(runs / plan['runtime_setup_directory'] / 'setup_state.json')
    campaign = read(runs / plan.get('campaign_state', 'qwen4_campaign_v1/state.json'))
    vllm_imports = read(runs / plan.get('vllm_imports_state', '__missing__'))
    vllm_smoke = read(runs / plan.get('vllm_smoke_state', '__missing__'))
    vllm_image = read(runs / plan.get('vllm_image_state', '__missing__'))
    zero = read(runs / plan.get('zero_shot_output', 'editval200_v1/Qwen4-35B-A3B-ZeroShot') / 'generation_summary.json')
    zero_folder = runs / plan['zero_shot_output']
    zero_identity = read(zero_folder / 'eval_run.json')
    zero_ids = set(zero_identity.get('case_ids', []))
    # A batch summary arrives only after every answer in the batch is saved.
    # Count the canonical per-case receipts so live progress includes partial batches.
    submitted = sum((zero_folder / 'cases' / case / 'call_started.json').is_file() for case in zero_ids)
    returned = sum((zero_folder / 'cases' / case / 'call_metadata.json').is_file() for case in zero_ids)
    runtime_versions = setup.get('versions')
    if plan.get('evaluation_backend') == 'vllm':
        runtime_versions = {'torch': vllm_imports.get('torch'), 'cuda': vllm_imports.get('cuda'),
                            'vllm': vllm_imports.get('vllm'),
                            'transformers': zero_identity.get('transformers_version')}
    trained = read(runs / plan.get('sft_evaluation_output', 'editval200_v1/SFT-Qwen4-35B-A3B-native-e1.00-step2515') / 'generation_summary.json')
    training = runs / plan.get('sft_output', 'qwen4_full_sft_v1/train')
    state = read(training / 'state.json')
    metrics = training / 'metrics.jsonl'
    curve = []
    if metrics.exists():
        raw = metrics.read_text()
        lines = raw.splitlines() if raw.endswith('\n') else raw.splitlines()[:-1]
        curve = [[m['dataset_passes'], m['loss']] for line in lines if line.strip()
                 for m in [json.loads(line)]]
    scores = read(runs / plan.get('scores_output', 'paper_checkpoint_scores_qwen4_v1') / 'summary.json')
    quality = scores.get('suites', {}).get('editval', {}).get('models', {})
    zero_quality = quality.get('Qwen4-35B-A3B-ZeroShot', {})
    execution_complete = zero.get('execution_complete') is True
    status = plan['status'] if plan.get('runtime_manifest') else campaign.get('stage', plan['status'])
    if execution_complete:
        status = 'zero_shot_scored' if zero_quality.get('final_comparison_ready') else 'zero_shot_scoring'
    gradient = read(training / 'gradient_check.json')
    return {'model_id': plan['model_id'], 'model_revision': plan['model_revision'],
        'training_job': plan['training_job'], 'gpu_count': plan['gpu_count'],
        'gpu_model': plan.get('gpu_model'),
        'gpu_resource_state': plan.get('gpu_resource_state'),
        'status': status,
        'backend': plan.get('evaluation_backend', 'transformers'),
        'download_stage': download.get('stage'),
        'downloaded_weight_bytes': sum(p.stat().st_size for p in shards),
        'downloaded_shards': len(shards), 'total_shards': 33,
        'expected_model_bytes': plan['storage']['model_bytes'],
        'model_snapshot_verified': bool(read(model / 'model_snapshot_complete.json')),
        'runtime_stage': setup.get('stage'), 'runtime_versions': runtime_versions,
        'vllm_runtime': {k: vllm_imports.get(k) for k in ['stage', 'torch', 'cuda', 'vllm', 'device', 'visible_gpus']},
        'vllm_image': {k: vllm_image.get(k) for k in ['stage', 'extracted_layers', 'layers']},
        'vllm_smoke': {k: vllm_smoke.get(k) for k in ['stage', 'generated_text', 'output_tokens', 'generate_seconds', 'native_input_match']},
        'zero_shot': {'generated': max(zero.get('recorded', 0), returned), 'submitted': submitted,
                      'model_ready': bool(read(zero_folder / 'model_ready.json')), 'scheduled': 200,
                      'execution_complete': execution_complete,
                      'produced_images': zero.get('statuses', {}).get('generated_pending_score'),
                      'quality': zero_quality},
        'sft_evaluation': {'generated': trained.get('recorded', 0), 'scheduled': 200,
                          'quality': quality.get('SFT-Qwen4-35B-A3B-native-e1.00-step2515', {})},
        'sft': {'step': state.get('step', 0), 'dataset_passes': state.get('dataset_passes', 0),
                'execution_status': plan['sft'].get('execution_status'),
                'loss': state.get('loss'), 'rows': 20120, 'planned_epochs': 1,
                'expected_updates': 2515, 'loss_curve': curve,
                'full_parameter_update_verified': gradient.get('optimizer_step_applied') is True
                    and gradient.get('vision_master_delta_l1', 0) > 0
                    and gradient.get('language_master_delta_l1', 0) > 0},
        'code_commit': plan.get('code_commit'), 'rl_paused': True}
