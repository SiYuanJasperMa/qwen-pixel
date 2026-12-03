import hashlib
import importlib.util
import json
from pathlib import Path
import shutil


REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('dashboard_counts', REPO / 'scripts/collect_dashboard_experiments.py')
dashboard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dashboard)


def saved_timeout(tmp_path):
    commit = hashlib.sha256(str(tmp_path).encode()).hexdigest()[:40]
    frozen = tmp_path / 'training_code' / commit / 'benchmarks/five_suite_20261128'
    frozen.mkdir(parents=True)
    for name in ['reconcile_editval_scores.py', 'execution_budget_verdict.py']:
        shutil.copyfile(REPO / 'benchmarks/five_suite_20261128' / name, frozen / name)
    shutil.copyfile(REPO / 'scripts/generation_protocol_failures.py', frozen / 'generation_protocol_failures.py')
    source = tmp_path / 'source.png'
    source.write_bytes(b'frozen source bytes')
    source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    task = {'id': 'case1', 'image': str(source), 'instruction': 'change tree color', 'source_sha256': source_sha}
    folder = tmp_path / 'model'
    case = folder / 'cases/case1'
    case.mkdir(parents=True)
    generation = {'id': 'case1', 'model': 'model', 'instruction': task['instruction'],
                  'source_sha256': source_sha, 'status': 'timeout',
                  'call_metadata': {'output_tokens': 100, 'truncated': False, 'finish_reason': 'stop'},
                  'execution': {'status': 'timeout', 'error': 'timeout', 'execution_environment': 'frozen'}}
    (case / 'result.json').write_text(json.dumps(generation))
    (case / 'program.py').write_text('def edit(image): return image\n')
    (case / 'visible_answer.txt').write_text('completed answer')
    score = {'case_id': 'case1', 'source_sha256': source_sha, 'status': 'method_failure', 'image_pass': False}
    classify = dashboard.frozen_checkpoint_classifier(tmp_path, commit)
    return task, folder, case, score, classify


def test_unconfirmed_timeout_remains_pending_despite_raw_failure_label(tmp_path):
    task, folder, _, score, classify = saved_timeout(tmp_path)
    counts = dashboard.checkpoint_verdict_counts([task], folder, [score], classify)
    assert counts['completed'] == 0
    assert counts['method_failures'] == 0
    assert counts['pending']['execution_pending'] == 1
    assert counts['overall_pass_rate'] is None


def test_verified_same_code_replay_counts_as_budget_failure(tmp_path):
    task, folder, case, score, classify = saved_timeout(tmp_path)
    hashes = {name: hashlib.sha256((case / name).read_bytes()).hexdigest()
              for name in ['result.json', 'program.py', 'visible_answer.txt']}
    history = case / 'execution_retry_history'
    history.mkdir()
    (history / 'original_result_v1.json').write_bytes((case / 'result.json').read_bytes())
    receipt = {'status': 'replay_did_not_produce_output', 'case_id': task['id'], 'model': 'model',
               'source_sha256': task['source_sha256'], 'timeout_seconds': 60, 'model_calls': 0,
               'original_hashes': hashes, 'execution': {'status': 'timeout', 'execution_environment': 'frozen'}}
    (case / 'execution_retry_v1.json').write_text(json.dumps(receipt))
    counts = dashboard.checkpoint_verdict_counts([task], folder, [score], classify)
    assert counts['completed'] == 1
    assert counts['execution_budget_failures'] == 1
    assert counts['method_failures'] == 0
    assert counts['image_pass'] == 0
    assert counts['verdicts_complete'] is True
    assert counts['final_comparison_ready'] is False
    assert counts['overall_pass_rate'] is None


def test_strict_quality_threshold_overrides_raw_pass(tmp_path):
    task, folder, _, score, classify = saved_timeout(tmp_path)
    score.update(status='judged', image_pass=True, mean_score=4.5, judge_protocol='frozen',
                 judge={'instruction_adherence': 5, 'preservation': 5, 'visual_quality': 3,
                        'target_extent_score': 5, 'target_extent_complete': True, 'pass': True})
    counts = dashboard.checkpoint_verdict_counts([task], folder, [score], classify)
    assert counts['judged'] == 1
    assert counts['image_pass'] == 0
    assert counts['final_comparison_ready'] is False


def test_full_sft_sources_lists_parent_before_continuation(tmp_path):
    pointer = {'run_name': 'child', 'resumed_from_run': 'parent'}
    assert dashboard.full_sft_sources(tmp_path, pointer) == [
        ('parent', tmp_path / 'runs/parent/train'), ('child', tmp_path / 'runs/child/train')]
    assert dashboard.full_sft_sources(tmp_path, {'run_name': 'solo'}) == [('solo', tmp_path / 'runs/solo/train')]
    assert dashboard.full_sft_sources(tmp_path, {}) == [('full_sft27_native_fsdp8_v1', tmp_path / 'runs/full_sft27_native_fsdp8_v1/train')]
