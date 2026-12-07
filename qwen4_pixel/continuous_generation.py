"""Drain public vLLM offline requests as they finish, without batch barriers."""


def completions(engine, prompts, sampling, items, on_enqueued):
    if len(prompts) != len(items) or not items:
        raise ValueError('Every queued prompt needs exactly one input identity')
    ids = engine.enqueue(prompts, sampling, use_tqdm=False)
    if len(ids) != len(items) or len(set(ids)) != len(ids):
        raise ValueError('vLLM returned incomplete or duplicate request identities')
    # This pinned vLLM returns randomized internal IDs from enqueue(), but
    # RequestOutput carries external_req_id. Read the actual engine mapping;
    # never strip a suffix or infer IDs from output order.
    states = engine.llm_engine.output_processor.request_states
    external = [states[rid].external_req_id for rid in ids]
    if any(not isinstance(rid, str) for rid in external) or len(set(external)) != len(external):
        raise ValueError('vLLM external request identities are missing or duplicated')
    pending = dict(zip(external, items))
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
