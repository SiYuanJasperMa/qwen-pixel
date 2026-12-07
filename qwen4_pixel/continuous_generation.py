"""Drain public vLLM offline requests as they finish, without batch barriers."""


def completions(engine, prompts, sampling, items, on_enqueued):
    if len(prompts) != len(items) or not items:
        raise ValueError('Every queued prompt needs exactly one input identity')
    ids = engine.enqueue(prompts, sampling, use_tqdm=False)
    if len(ids) != len(items) or len(set(ids)) != len(ids):
        raise ValueError('vLLM returned incomplete or duplicate request identities')
    pending = dict(zip(ids, items))
    on_enqueued(dict(pending))
    while engine.llm_engine.has_unfinished_requests():
        for response in engine.llm_engine.step():
            if not response.finished:
                continue
            if response.request_id not in pending:
                raise ValueError('Unknown or duplicate completed vLLM request')
            yield pending.pop(response.request_id), response
    if pending:
        raise ValueError('vLLM stopped before all queued requests completed')
