"""Recognize a confirmed protocol timeout without assigning an image quality grade."""
import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def confirmed_budget_failure(task, generation, folder):
    if generation.get('image') or (generation.get('execution') or {}).get('output'):
        return None
    if (generation.get('execution') or {}).get('status') != 'timeout':
        return None
    meta = generation.get('call_metadata') or {}
    if not meta.get('output_tokens') or meta.get('truncated'):
        return None
    folder = Path(folder)
    try:
        path = folder / 'execution_retry_v1.json'
        receipt = json.loads(path.read_text())
        if (receipt.get('status') != 'replay_did_not_produce_output' or
                (receipt.get('execution') or {}).get('status') != 'timeout' or
                receipt.get('timeout_seconds') != 60 or receipt.get('model_calls') != 0):
            return None
        if (receipt.get('case_id') != task['id'] or generation.get('id') != task['id'] or
                receipt.get('model') != generation.get('model') or
                receipt.get('source_sha256') != task['source_sha256'] or
                generation.get('source_sha256') != task['source_sha256'] or
                generation.get('instruction') != task['instruction']):
            return None
        if (receipt['execution'].get('execution_environment') !=
                generation['execution'].get('execution_environment')):
            return None
        if sha(Path(task['image'])) != task['source_sha256']:
            return None
        for name in ['result.json', 'program.py', 'visible_answer.txt']:
            if sha(folder / name) != receipt['original_hashes'][name]:
                return None
        if ((folder / 'execution_retry_history/original_result_v1.json').read_bytes() !=
                (folder / 'result.json').read_bytes()):
            return None
    except (OSError, KeyError, TypeError, json.JSONDecodeError):
        return None
    return {'status': 'execution_budget_failure', 'image_pass': False,
            'failure_kind': 'completed_program_timed_out_in_original_and_one_same_code_60s_replay',
            'semantic_quality_judged': False, 'completed_response_evidence': True,
            'execution_deadline_seconds': 60, 'replay_receipt_sha256': sha(path),
            'root_cause_scope': 'protocol deadline exceeded; underlying platform/user bottleneck not classified'}
