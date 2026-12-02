"""Recognize evidenced generation-budget and syntax failures without model calls."""


def confirmed_protocol_failure(generation):
    identity = generation.get('identity') or {}
    used = generation.get('completion_tokens')
    cap = identity.get('max_new_tokens')
    if (generation.get('status') == 'output_truncated' and generation.get('finished') is False
            and type(used) is int and type(cap) is int and used == cap and cap > 0):
        return 'generation_output_budget_exhausted'
    if generation.get('error_type') in ('IndentationError', 'TabError'):
        return 'completed_program_syntax_error'
    error = str(generation.get('error') or (generation.get('execution') or {}).get('error') or '')
    if '_UFuncOutputCastingError:' in error:
        return 'completed_program_numpy_cast_error'
    meta = generation.get('call_metadata') or {}
    execution = generation.get('execution') or {}
    if (execution.get('status') == 'failed' and type(meta.get('output_tokens')) is int
            and meta['output_tokens'] > 0 and not meta.get('truncated')
            and all(marker in error for marker in
                    ['PIL.Image.DecompressionBombError:', 'ImageFont.py', 'getmask2', 'self.font.render'])):
        return 'completed_program_font_render_exceeds_PIL_pixel_limit'
    return None
