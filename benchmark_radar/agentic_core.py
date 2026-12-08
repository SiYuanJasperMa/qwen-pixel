"""Small source-only execution/visual feedback protocol, with no judge feedback."""
import hashlib
import json
import ast

MODEL = 'GPT-6.1-Sol'
NAME = 'GPT-6.1-Sol-Agentic-3call'
PROTOCOL = 'gpt61_source_only_execute_view_refine_3call_v1'
SYSTEM = ('You edit a source RGB image with a Python pixel program. You may inspect execution feedback '
          'and the current edited image, decide to finish, or return a complete refined program. '
          'Use only the original source and instruction. No target image or quality judge is available.')


def parse_action(text):
    decoder = json.JSONDecoder()
    for index, char in enumerate(text):
        if char != '{':
            continue
        try:
            value, _ = decoder.raw_decode(text[index:])
        except ValueError:
            continue
        if not isinstance(value, dict):
            continue
        decision = value.get('decision')
        if decision is None and isinstance(value.get('executable_code'), str):
            decision = 'refine'
        if decision not in ('finish', 'refine'):
            continue
        if decision == 'refine' and not isinstance(value.get('executable_code'), str):
            raise ValueError('Refine requires a complete executable_code string')
        return {**value, 'decision': decision}
    raise ValueError('Expected one complete JSON finish/refine action')


def feedback_prompt(task, latest_code, execution, current_image_available, round_index):
    # Only the generator's code and actual executor feedback enter the prompt.
    error = str(execution.get('error') or '')[-1600:]
    text = f'''Original editing instruction: {task['instruction']}
This is feedback round {round_index}/2. Image 1 is the unchanged original source.
'''
    if current_image_available:
        text += ('Image 2 is the current valid edited artifact. Inspect it for the requested edit, '
                 'the complete target, visual quality, and preservation of unrelated content.\n')
    else:
        text += 'No valid edited image has been produced yet. Use the actual execution error below.\n'
    text += f'''Latest attempted program (it may have failed and was then NOT applied):
<previous_program>
{latest_code}
</previous_program>
Execution status: {execution.get('status', 'not_available')}
Execution feedback:
<execution_feedback>
{error}
</execution_feedback>

Decide yourself whether to finish or refine. There is no judge score or desired target image.
To keep the current valid artifact, return JSON with decision="finish" and a short reason.
To refine, return JSON with decision="refine", a short reason, and executable_code containing
ONE COMPLETE def edit(image) program returning a PIL RGB image. It will always run on the
ORIGINAL source, not on Image 2. A failed proposal leaves the last valid artifact unchanged.
Use image.size and source-relative coordinates; preserve unrelated content.
Available libraries: PIL, numpy as np, classical cv2, math and random. No external files,
network, shell, learned generators or segmenters, or embedded output bitmaps.
'''
    # api_probe.native_call formats a template; preserve literal braces inside code/instructions.
    return text.replace('{', '{{').replace('}', '}}')


def budget_tokens(prompt_template, encoding, max_output=8192):
    text = prompt_template.format(instruction='')
    text_tokens = len(encoding.encode(SYSTEM + '\n' + text, disallowed_special=()))
    return {'text_tokens_estimate': text_tokens, 'reserved_image_tokens': 4096,
            'reserved_output_tokens': max_output,
            'reserved_context_tokens': text_tokens + 4096 + max_output,
            'within_budget': text_tokens + 4096 + max_output <= 16384,
            'tokenizer': getattr(encoding, 'label', 'o200k_base estimate; provider usage retained')}


def update_artifact(current, proposal, execution):
    if execution.get('status') == 'passed' and execution.get('output'):
        return {'image': execution['output'], 'code': proposal,
                'execution': execution, 'retained_after_failure': False}
    return current


def source_only_helpers(code):
    for node in ast.walk(ast.parse(code)):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            continue
        if node.func.id == 'load_image':
            if not node.args or not isinstance(node.args[0], ast.Constant) or node.args[0].value != 'input.png':
                raise ValueError('load_image may read only the provided input.png source')
        if node.func.id == 'save_image':
            if len(node.args) < 2 or not isinstance(node.args[1], ast.Constant) or node.args[1].value not in ('output.png', 'edited.png'):
                raise ValueError('save_image may write only local execution outputs')


def candidate_identity(task, baseline, baseline_score, expected_model=MODEL):
    for field in ('id', 'instruction', 'source_sha256'):
        if baseline.get(field) != task[field] or baseline_score.get(field) != task[field]:
            raise ValueError('Baseline and score must match the exact fixed case: ' + field)
    if baseline.get('model') != expected_model or baseline_score.get('model') != expected_model:
        raise ValueError('Only the exact frozen baseline model may initialize this protocol')
    if baseline_score.get('status') not in ('judged', 'method_failure'):
        raise ValueError('Baseline must have a resolved original score')


def paired_metrics(pairs):
    import math
    total = len(pairs)
    gained = sum(not old and new for old, new in pairs)
    lost = sum(old and not new for old, new in pairs)
    discordant = gained + lost
    p = (min(1., 2 * sum(math.comb(discordant, i) for i in range(min(gained, lost) + 1))
             / (2 ** discordant)) if discordant else 1.)
    return {'paired_cases': total, 'baseline_successes': sum(a for a, b in pairs),
            'agentic_successes': sum(b for a, b in pairs), 'gained': gained, 'lost': lost,
            'delta_pp': 100 * (gained - lost) / total if total else None,
            'exact_mcnemar_p': p, 'test': 'two-sided exact McNemar'}
