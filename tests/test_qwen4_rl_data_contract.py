import json
from pathlib import Path
import pytest


def test_prepared_rl_prompts_have_no_teacher_response_or_test_inputs():
    root = Path('/mnt/bn/embodied-lf3/masiyuan/qwen_pixel/benchmarks/five_suite_20261128/runs')
    data = root / 'qwen4_rl_r128_step4500_20261208/input'
    if not data.exists():
        pytest.skip('Workspace RL dataset not mounted')
    rows = [json.loads(l) for l in (data / 'train.jsonl').read_text().splitlines()]
    tasks = [json.loads(l) for l in (data / 'tasks.jsonl').read_text().splitlines()]
    benchmark = [json.loads(l) for l in (root / 'radar_bench500_v1/inputs/tasks.jsonl').read_text().splitlines()]
    assert len(rows) == len(tasks) == 512
    assert all([m['role'] for m in row['messages']] == ['system', 'user'] for row in rows)
    assert all(task['split'] == 'train' and task['construction_mode'] == 'rft'
               and task['no_target_input'] is True for task in tasks)
    assert not {task['source_sha256'] for task in tasks} & {task['source_sha256'] for task in benchmark}
    assert [json.loads(row['solution']) for row in rows] == tasks
    assert all('answer' not in row and 'target' not in row for row in rows)
