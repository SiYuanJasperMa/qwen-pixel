import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import pytest
from qwen4_pixel import stream_execute as stream


def setup_case(tmp_path):
    source = tmp_path / 'source.png'
    source.write_bytes(b'frozen source')
    task = dict(id='case1', image=str(source), source_sha256=stream.sha(source),
                instruction='edit one region', benchmark='MagicBrush', edit_type='color', source_group='a')
    output = tmp_path / 'output'
    case = output / 'cases' / task['id']
    case.mkdir(parents=True)
    stream.write(case / 'input_identity.json', {'native_input_sha256': task['source_sha256'],
                                               'native_expanded_input_tokens': 42})
    stream.write(case / 'call_started.json', {'calls': 1})
    stream.write(case / 'raw_token_ids.json', [1, 2])
    (case / 'visible_answer.txt').write_text('saved answer')
    meta = dict(input_tokens=42, output_tokens=2, truncated=False, finish_reason='stop', backend='vllm')
    return task, output, case, meta


def test_partial_reply_is_pending(tmp_path):
    task, output, case, meta = setup_case(tmp_path)
    with patch.object(stream, 'execute') as execute:
        assert stream.consume(task, output, 'model') == 'pending'
        (case / 'call_metadata.json').write_text('{')
        assert stream.consume(task, output, 'model') == 'pending'
        execute.assert_not_called()


def test_terminal_case_never_runs_twice_or_changes_generator_markers(tmp_path):
    task, output, case, meta = setup_case(tmp_path)
    stream.write(case / 'call_metadata.json', meta)
    stream.write(output / 'generation_summary.json', {'recorded': 1})
    before = (output / 'generation_summary.json').read_bytes()

    def execute(t, c, text, metadata, name, backend):
        stream.write(c / 'result.json', dict(t, model=name, protocol=stream.PROTOCOL,
                                           status='method_failure', model_call_complete=True))
        return 'method_failure'

    with patch.object(stream, 'execute', side_effect=execute) as mock:
        assert stream.consume(task, output, 'model') == 'method_failure'
        assert stream.consume(task, output, 'model') == 'skipped'
        assert mock.call_count == 1
        summary = stream.sweep([task, dict(task, id='case2')], output, 'model', 2)
        assert summary['resolved'] == 1 and summary['complete'] is False
        assert not (output / 'execution_exit.json').exists()
    assert (output / 'generation_summary.json').read_bytes() == before
    assert not (output / 'generation_exit.json').exists()


@pytest.mark.parametrize('corruption', ['source', 'calls', 'tokens', 'input_mismatch'])
def test_identity_corruption_blocks_execution(tmp_path, corruption):
    task, output, case, meta = setup_case(tmp_path)
    stream.write(case / 'call_metadata.json', meta)
    if corruption == 'source':
        Path(task['image']).write_bytes(b'changed')
    elif corruption == 'calls':
        stream.write(case / 'call_started.json', {'calls': 2})
    elif corruption == 'tokens':
        stream.write(case / 'raw_token_ids.json', [1])
    else:
        stream.write(case / 'input_mismatch.json', {'actual': [9]})
    with patch.object(stream, 'execute') as execute:
        with pytest.raises(ValueError):
            stream.consume(task, output, 'model')
        execute.assert_not_called()


def test_score_pending_retry_preserves_failed_attempt(tmp_path):
    from benchmark_radar import run
    from types import SimpleNamespace
    task, output, case, meta = setup_case(tmp_path)
    root = tmp_path / 'radar'
    model = 'model'
    destination = root / 'scores' / model / 'case1.json'
    old = dict(task, model=model, status='score_pending', at=1, error='rate limit')
    run.write(destination, old)
    run.write(destination.with_suffix('.started.json'), {'calls': 1})
    run.write(destination.with_suffix('.raw.json'), {'raw_reply': 'original raw reply'})
    run.write(root / 'generation' / model / 'cases/case1/result.json',
              dict(task, model=model, image=None, status='method_failure', model_call_complete=True))
    run.score_once({'models': [model]}, SimpleNamespace(root=root, workers=1), [task])
    assert run.read(destination)['status'] == 'method_failure'
    archived = list((destination.parent / 'attempts/case1').glob('*'))
    assert len(archived) == 1
    assert run.read(archived[0] / destination.name) == old
    assert run.read(archived[0] / 'case1.raw.json')['raw_reply'] == 'original raw reply'
