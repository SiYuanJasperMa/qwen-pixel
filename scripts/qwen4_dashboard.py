"""Public Qwen4 progress, with no model calls and no private paths."""
import hashlib
import json
from datetime import datetime, timezone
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
    inventory = plan.get('gpu_resource_inventory', {})
    idle_file = runs / inventory.get('idle_candidate_resource', '__missing__')
    idle = read(idle_file)
    idle_bound = bool(idle_file.is_file()
        and hashlib.sha256(idle_file.read_bytes()).hexdigest() == inventory.get('idle_candidate_sha256')
        and idle.get('control_plane') == plan['control_plane']
        and idle.get('verified_idle_gpu_count') == 8
        and len(idle.get('gpu_rows', [])) == 8
        and all(row.get('memory_used_mib') == row.get('utilization_percent') == 0 for row in idle['gpu_rows'])
        and idle.get('gpu_process_query', {}).get('exit_code') == 0
        and not idle.get('gpu_process_query', {}).get('output', '').strip())
    idle_age = ((datetime.now(timezone.utc) - datetime.fromisoformat(idle['checked_at'].replace('Z', '+00:00'))).total_seconds()
                if idle_bound else None)
    idle_fresh = idle_bound and 0 <= idle_age <= 600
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
    training_ready = read(training / 'model_ready_rank0.json')
    audit_config = plan['sft'].get('input_budget_audit', {})
    audit_folder = runs / audit_config.get('output', '__missing__')
    audit = read(audit_folder / 'summary.json')
    audit_receipt = read(runs / audit_config.get('verified_receipt', '__missing__'))
    audit_summary = audit_folder / 'summary.json'
    audit_verified = bool(
        audit_summary.is_file()
        and audit_receipt.get('input_budget_passed') is True
        and audit.get('full_dataset_checked') is True
        and audit.get('data_sha256') == plan['sft']['data_sha256']
        and audit.get('model_revision') == plan['model_revision']
        and audit.get('recorded') == plan['sft']['rows']
        and hashlib.sha256(audit_summary.read_bytes()).hexdigest()
            == audit_receipt.get('summary_sha256'))
    capacity_config = plan['sft'].get('cpu_capacity_audit', {})
    capacity_file = runs / capacity_config.get('output', '__missing__') / 'summary.json'
    capacity = read(capacity_file)
    capacity_verified = bool(capacity_file.is_file()
        and capacity.get('cpu_meta_scope_verified') is True
        and capacity.get('model_revision') == plan['model_revision']
        and hashlib.sha256(capacity_file.read_bytes()).hexdigest() == capacity_config.get('summary_sha256'))
    row_config = plan['sft'].get('cpu_row_shard_validation', {})
    row_file = runs / row_config.get('output', '__missing__') / 'summary.json'
    row_check = read(row_file)
    row_verified = bool(row_file.is_file() and row_check.get('passed') is True
        and row_check.get('qwen_checkpoint_loaded') is False
        and row_check.get('native_full_model_integrated') is False
        and hashlib.sha256(row_file.read_bytes()).hexdigest() == row_config.get('summary_sha256'))
    io_config = plan['sft'].get('cpu_checkpoint_io_validation', {})
    io_file = runs / io_config.get('output', '__missing__') / 'summary.json'
    io_check = read(io_file)
    io_verified = bool(io_file.is_file() and io_check.get('passed') is True
        and io_check.get('model_revision') == plan['model_revision']
        and io_check.get('full_model_checkpoint_export_verified') is False
        and hashlib.sha256(io_file.read_bytes()).hexdigest() == io_config.get('summary_sha256'))
    structure_config = plan['sft'].get('native_meta_row_structure', {})
    structure_file = runs / structure_config.get('output', '__missing__') / 'summary.json'
    structure = read(structure_file)
    structure_verified = bool(structure_file.is_file() and structure.get('passed') is True
        and structure.get('model_revision') == plan['model_revision']
        and structure.get('checkpoint_tensor_payload_loaded') is False
        and hashlib.sha256(structure_file.read_bytes()).hexdigest() == structure_config.get('summary_sha256'))
    optimizer_config = plan['sft'].get('cpu_owned_optimizer_validation', {})
    optimizer_file = runs / optimizer_config.get('output', '__missing__') / 'summary.json'
    owned_optimizer = read(optimizer_file)
    optimizer_verified = bool(optimizer_file.is_file()
        and owned_optimizer.get('passed') is True
        and owned_optimizer.get('code_commit') == optimizer_config.get('code_commit')
        and owned_optimizer.get('world_size') == owned_optimizer.get('rank_reports') == 8
        and owned_optimizer.get('pretrained_weights_loaded') is False
        and owned_optimizer.get('sft_launched') is False
        and owned_optimizer.get('full_gpu_runtime_integration_verified') is False
        and hashlib.sha256(optimizer_file.read_bytes()).hexdigest() == optimizer_config.get('summary_sha256'))
    candidate_config = plan['sft'].get('cpu_checkpoint_candidate_validation', {})
    candidate_file = runs / candidate_config.get('output', '__missing__') / 'summary.json'
    candidate = read(candidate_file)
    candidate_verified = bool(candidate_file.is_file() and candidate.get('passed') is True
        and candidate.get('model_revision') == plan['model_revision']
        and candidate.get('code_commit') == candidate_config.get('code_commit')
        and candidate.get('pretrained_tensor_payload_loaded') is False
        and candidate.get('full_saved_state_schema_verified') is True
        and len(candidate.get('native_persistent_buffer_keys', [])) == 3
        and candidate.get('full_model_checkpoint_export_verified') is False
        and hashlib.sha256(candidate_file.read_bytes()).hexdigest() == candidate_config.get('summary_sha256'))
    coordinator_config = plan['sft'].get('cpu_optimizer_coordinator_validation', {})
    coordinator_file = runs / coordinator_config.get('output', '__missing__') / 'summary.json'
    coordinator = read(coordinator_file)
    coordinator_verified = bool(coordinator_file.is_file() and coordinator.get('passed') is True
        and coordinator.get('code_commit') == coordinator_config.get('code_commit')
        and coordinator.get('model_revision') == plan['model_revision']
        and coordinator.get('world_size') == coordinator.get('rank_reports') == 8
        and coordinator.get('all_rank_preflight_before_optimizer_mutation_verified') is True
        and coordinator.get('full_qwen4_trainer_integrated') is False
        and coordinator.get('pretrained_weights_loaded') is False
        and coordinator.get('sft_launched') is False
        and hashlib.sha256(coordinator_file.read_bytes()).hexdigest() == coordinator_config.get('summary_sha256'))
    native_buffer_config = plan['sft'].get('cpu_native_buffer_validation', {})
    native_buffer_file = runs / native_buffer_config.get('output', '__missing__') / 'summary.json'
    native_buffers = read(native_buffer_file)
    native_buffer_verified = bool(native_buffer_file.is_file() and native_buffers.get('passed') is True
        and native_buffers.get('code_commit') == native_buffer_config.get('code_commit')
        and native_buffers.get('model_revision') == plan['model_revision']
        and len(native_buffers.get('generated_buffers', [])) == 4
        and native_buffers.get('generated_buffer_dtype') == 'float32'
        and native_buffers.get('all_parameters_remain_meta') is True
        and native_buffers.get('pretrained_weights_loaded') is False
        and native_buffers.get('sft_launched') is False
        and hashlib.sha256(native_buffer_file.read_bytes()).hexdigest() == native_buffer_config.get('summary_sha256'))
    trainer_config = plan['sft'].get('native_trainer', {})
    trainer_file = runs / trainer_config.get('CPU_validation_output', '__missing__') / 'summary.json'
    trainer = read(trainer_file)
    trainer_verified = bool(trainer_file.is_file() and trainer.get('passed') is True
        and trainer.get('code_commit') == trainer_config.get('code_commit')
        and trainer.get('model_revision') == plan['model_revision']
        and trainer.get('world_size') == trainer.get('rank_reports') == 8
        and trainer.get('source_entrypoint_assembled') is True
        and trainer.get('deferred_launch_guard_before_torch_verified') is True
        and trainer.get('pretrained_weights_loaded') is False
        and trainer.get('sft_launched') is False
        and trainer.get('native_gpu_runtime_integration_verified') is False
        and hashlib.sha256(trainer_file.read_bytes()).hexdigest() == trainer_config.get('CPU_summary_sha256'))
    return {'model_id': plan['model_id'], 'model_revision': plan['model_revision'],
        'training_job': plan['training_job'], 'gpu_count': plan['gpu_count'],
        'gpu_model': plan.get('gpu_model'),
        'gpu_resource_state': plan.get('gpu_resource_state'),
        'idle_gpu_candidate': {
            'found': idle_bound, 'verified': idle_fresh,
            'job_run_id': idle.get('job_run_id') if idle_bound else None,
            'gpu_model': idle.get('gpu_model') if idle_bound else None,
            'count': idle.get('verified_idle_gpu_count') if idle_fresh else None,
            'checked_at': idle.get('checked_at') if idle_bound else None,
            'native_CUDA_query_status': idle.get('native_CUDA_query_status') if idle_bound else None,
            'native_CUDA_initialization_verified': idle.get('native_CUDA_initialization_verified') if idle_bound else None,
            'runtime_versions': idle.get('runtime_versions') if idle_bound else None,
            'native_model_ready_verified': idle.get('native_model_ready_verified') if idle_bound else None,
            'installed_versions': idle.get('installed_package_metadata', {}).get('installed_versions') if idle_bound else None},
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
        'sft_evaluation': {'generated': trained.get('recorded'), 'scheduled': 200,
                          'quality': quality.get('SFT-Qwen4-35B-A3B-native-e1.00-step2515', {})},
        'sft': {'step': state.get('step'), 'dataset_passes': state.get('dataset_passes'),
                'execution_status': plan['sft'].get('execution_status'),
                'loss': state.get('loss'), 'rows': 20120, 'planned_epochs': 1,
                'expected_updates': 2515, 'loss_curve': curve,
                'input_budget': {
                    'verified': audit_verified,
                    'rows': audit.get('recorded') if audit_verified else None,
                    'context_tokens_max': audit.get('context_tokens', {}).get('max') if audit_verified else None,
                    'context_limit': audit.get('context_limit') if audit_verified else None,
                    'assistant_tokens_max': audit.get('assistant_tokens', {}).get('max') if audit_verified else None,
                    'actor_output_limit': audit.get('actor_output_limit') if audit_verified else None,
                    'scope': 'CPU native encoding, prefix, labels and length budgets',
                    'training_launched': audit.get('training_launched') if audit_verified else None},
                'full_parameter_preparation': {
                    'cpu_scope_verified': capacity_verified,
                    'checked_trainer_freezes_ngram': capacity.get('checked_trainer_freezes_ngram') if capacity_verified else None,
                    'naive_zero3_minimum_peak_gib': capacity.get('naive_zero3_minimum_peak_gib') if capacity_verified else None,
                    'gpu_count_assumption': capacity.get('world_size_assumption') if capacity_verified else None,
                    'gpu_memory_gib_assumption': capacity.get('nominal_gpu_gib_assumption') if capacity_verified else None,
                    'gpu_update_verified': capacity.get('full_parameter_gpu_update_verified') if capacity_verified else None,
                    'memory_estimate_scope': 'Static lower bound; not a measured training peak'},
                'row_sharding_component': {
                    'cpu_verified': row_verified,
                    'scope': 'Synthetic CPU component test; full-model integration not verified',
                    'dtype': row_config.get('validation_dtype') if row_verified else None,
                    'world_size': row_check.get('world_size') if row_verified else None,
                    'max_gradient_error': row_check.get('max_embedding_gradient_error') if row_verified else None,
                    'full_model_integrated': row_check.get('native_full_model_integrated') if row_verified else None,
                    'gpu_validation': row_check.get('gpu_validation') if row_verified else None},
                'ngram_tensor_io': {
                    'cpu_verified': io_verified,
                    'scope': 'Tiny CPU pretrained-weight samples and tensor fragments only',
                    'sample_bytes': io_check.get('real_payload_sample_bytes') if io_verified else None,
                    'full_model_checkpoint_export_verified': io_check.get('full_model_checkpoint_export_verified') if io_verified else None,
                    'gpu_validation': io_check.get('gpu_validation') if io_verified else None},
                'native_meta_row_structure': {
                    'cpu_verified': structure_verified,
                    'scope': 'Meta model structure only; no weights, forward or trainer',
                    'world_size': structure.get('world_size') if structure_verified else None,
                    'names_and_other_shapes_preserved': structure.get('parameter_names_and_other_shapes_preserved') if structure_verified else None,
                    'vision_parameters_preserved': structure.get('vision_parameters_preserved') if structure_verified else None,
                    'gpu_runtime_verified': structure.get('full_gpu_runtime_integration_verified') if structure_verified else None},
                'owned_row_optimizer': {
                    'cpu_verified': optimizer_verified,
                    'scope': 'Synthetic CPU AdamW equivalence and owned-row updates only',
                    'world_size': owned_optimizer.get('world_size') if optimizer_verified else None,
                    'synthetic_updates': owned_optimizer.get('distributed_updates') if optimizer_verified else None,
                    'max_gradient_error': owned_optimizer.get('max_gradient_error') if optimizer_verified else None,
                    'max_master_error': owned_optimizer.get('max_master_error') if optimizer_verified else None,
                    'gpu_runtime_verified': owned_optimizer.get('full_gpu_runtime_integration_verified') if optimizer_verified else None},
                'checkpoint_candidate': {
                    'cpu_verified': candidate_verified,
                    'scope': 'CPU native export schema and tiny candidate indexes only',
                    'native_serialized_keys': candidate.get('native_serialized_keys') if candidate_verified else None,
                    'native_persistent_buffers': len(candidate.get('native_persistent_buffer_keys', [])) if candidate_verified else None,
                    'rejected_invalid_cases': len(candidate.get('rejection_cases', [])) if candidate_verified else None,
                    'full_model_checkpoint_export_verified': candidate.get('full_model_checkpoint_export_verified') if candidate_verified else None},
                'optimizer_step_coordinator': {
                    'cpu_verified': coordinator_verified,
                    'scope': 'Synthetic CPU core and owned-row optimizer boundary only',
                    'core_layouts': coordinator.get('core_layouts') if coordinator_verified else None,
                    'synthetic_updates_per_layout': coordinator.get('synthetic_updates_per_layout') if coordinator_verified else None,
                    'max_global_norm_error': coordinator.get('max_global_norm_error') if coordinator_verified else None,
                    'max_parameter_error': coordinator.get('max_parameter_error') if coordinator_verified else None,
                    'coordinated_preflight_verified': coordinator.get('all_rank_preflight_before_optimizer_mutation_verified') if coordinator_verified else None,
                    'full_qwen4_trainer_integrated': coordinator.get('full_qwen4_trainer_integrated') if coordinator_verified else None,
                    'gpu_parameter_update_verified': coordinator.get('gpu_parameter_update_verified') if coordinator_verified else None},
                'native_generated_buffers': {
                    'cpu_verified': native_buffer_verified,
                    'scope': 'Native meta model and generated CPU rotary buffers only',
                    'count': len(native_buffers.get('generated_buffers', [])) if native_buffer_verified else None,
                    'dtype': native_buffers.get('generated_buffer_dtype') if native_buffer_verified else None,
                    'saved_state_unchanged': native_buffers.get('saved_state_unchanged') if native_buffer_verified else None,
                    'all_parameters_remain_meta': native_buffers.get('all_parameters_remain_meta') if native_buffer_verified else None,
                    'full_qwen4_trainer_integrated': native_buffers.get('full_qwen4_trainer_integrated') if native_buffer_verified else None,
                    'gpu_parameter_update_verified': native_buffers.get('gpu_parameter_update_verified') if native_buffer_verified else None},
                'native_trainer_source': {
                    'CPU_verified': trainer_verified,
                    'scope': 'Assembled source, synthetic CPU loss/loading and native meta structure only',
                    'source_entrypoint_assembled': trainer.get('source_entrypoint_assembled') if trainer_verified else None,
                    'launch_guard_verified': trainer.get('deferred_launch_guard_before_torch_verified') if trainer_verified else None,
                    'native_gpu_runtime_integration_verified': trainer.get('native_gpu_runtime_integration_verified') if trainer_verified else None,
                    'gpu_parameter_update_verified': trainer.get('gpu_parameter_update_verified') if trainer_verified else None,
                    'complete_checkpoint_verified': trainer.get('complete_checkpoint_verified') if trainer_verified else None},
                'full_parameter_update_verified': training_ready.get('all_parameters_trainable') is True
                    and gradient.get('optimizer_step_applied') is True
                    and gradient.get('vision_master_delta_l1', 0) > 0
                    and gradient.get('language_master_delta_l1', 0) > 0
                    and gradient.get('ngram_master_delta_l1', 0) > 0},
        'code_commit': plan.get('code_commit'), 'rl_paused': True}
