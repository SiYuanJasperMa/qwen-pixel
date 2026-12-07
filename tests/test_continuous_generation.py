from types import SimpleNamespace
import pytest
from qwen4_pixel.continuous_generation import completions


class Engine:
    def __init__(self, outputs, ids=('r0', 'r1')):
        self.ids = list(ids)
        self.outputs = list(outputs)
        self.llm_engine = self
        self.output_processor = SimpleNamespace(request_states={rid: SimpleNamespace(external_req_id=rid)
                                                               for rid in ids})
        self.steps = 0

    def enqueue(self, prompts, sampling, use_tqdm):
        return self.ids

    def has_unfinished_requests(self):
        return bool(self.outputs)

    def step(self):
        self.steps += 1
        return self.outputs.pop(0)


def result(request, finished=True):
    return SimpleNamespace(request_id=request, finished=finished)


def test_streams_first_finished_request_without_waiting_for_straggler():
    engine = Engine([[result('r1')], [result('r0')]])
    receipts = []
    outputs = completions(engine, ['p0', 'p1'], None, ['case0', 'case1'], receipts.append)
    item, response = next(outputs)
    assert item == 'case1' and response.request_id == 'r1'
    assert engine.steps == 1 and engine.outputs
    assert receipts == [{'r0': 'case0', 'r1': 'case1'}]
    assert [item for item, _ in outputs] == ['case0']


@pytest.mark.parametrize('ids,outputs', [
    (('r0', 'r0'), []),
    (('r0', 'r1'), [[result('foreign')]]),
    (('r0', 'r1'), [[result('r0'), result('r0')]]),
    (('r0', 'r1'), [[result('r0')]]),
])
def test_refuses_duplicate_unknown_or_missing_requests(ids, outputs):
    with pytest.raises(ValueError):
        list(completions(Engine(outputs, ids), ['p0', 'p1'], None, ['case0', 'case1'], lambda x: None))


def test_uses_engine_mapping_when_enqueue_returns_randomized_internal_ids():
    engine = Engine([[result('external-1')], [result('external-0')]], ids=('opaque-a', 'opaque-b'))
    engine.output_processor.request_states['opaque-a'].external_req_id = 'external-0'
    engine.output_processor.request_states['opaque-b'].external_req_id = 'external-1'
    receipts = []
    result_items = [item for item, _ in completions(engine, ['p0', 'p1'], None, ['case0', 'case1'], receipts.append)]
    assert result_items == ['case1', 'case0']
    assert receipts == [{'external-0': 'case0', 'external-1': 'case1'}]
