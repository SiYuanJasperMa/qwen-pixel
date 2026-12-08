"""Frozen full-parameter GRPO outcome rules; pending evidence never becomes zero."""
import ast
import math
import statistics

VERSION = 'full27_source_only_format_outcome_grpo_v2'
DIMENSIONS = ('instruction_adherence', 'preservation', 'visual_quality', 'target_extent_score')
JUDGE_PROTOCOL = 'paper_gpt56sol_two_image_low_v3'
SAMPLING = {'temperature': .8, 'top_p': 1., 'top_k': -1,
            'repetition_penalty': 1., 'max_tokens': 6144,
            'logprobs_mode': 'processed_logprobs'}
REWARD_WEIGHTS = {'format': .05, 'execution': .05, 'continuous_effect': .55,
                  'strict_success': .35, 'no_op_penalty': .10}


def validate_edit_program(parsed):
    code = parsed.get('executable_code')
    if not isinstance(code, str) or not code.strip():
        raise ValueError('Missing complete executable_code field')
    tree = ast.parse(code)
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'edit']
    if len(functions) != 1:
        raise ValueError('Expected one top-level def edit(image) entry point')
    args = functions[0].args
    if (len(args.posonlyargs) + len(args.args) != 1 or args.vararg is not None
            or args.kwarg is not None or args.kwonlyargs):
        raise ValueError('edit must accept exactly one image argument')
    compile(tree, '<pixel_program>', 'exec')
    return code


def confirmed_program_failure(execution):
    """Require a program error; disk/runtime failures remain pending evidence."""
    if execution.get('status') not in ('failed','rejected'):return False
    error=str(execution.get('error',''))
    infrastructure=('No space left','Disk quota','Permission denied','MemoryError',
                    'cannot allocate memory','error while loading shared libraries',
                    "No module named 'cv2'","No module named 'numpy'","No module named 'PIL'")
    if not error or any(marker in error for marker in infrastructure):return False
    # The execution runner retains the traceback tail, which can omit its header.
    if ('cv2.error:' in error and any(marker in error for marker in
                    ('Unsupported format or combination of formats', 'Assertion failed', 'Bad argument'))):
        return True
    return error=='no output.png' or any(marker in error for marker in (
        'NameError:','UnboundLocalError:','TypeError:','ValueError:','AttributeError:','SyntaxError:',
        'ZeroDivisionError:','IndexError:','AxisError:','KeyError:','ImportError:'))


def reclassified_pending_failure(previous, execution):
    """Resolve only explicit program failures; unknown execution stays pending."""
    return (previous.get('status') == 'execution_pending' and previous.get('reward') is None
            and confirmed_program_failure(execution))


def outcome_reward(execution, judge=None, *, format_pass=None,
                   confirmed_failure=False, no_op=False):
    if type(format_pass) not in (bool, type(None)):
        raise ValueError('Format pass requires a verified boolean or pending evidence')
    if format_pass is None and execution.get('status') == 'passed' and execution.get('output'):
        format_pass = True
    format_reward = REWARD_WEIGHTS['format'] * format_pass if format_pass is not None else None
    components = {'format_pass': format_pass, 'format_reward': format_reward,
                  'execution_reward': None, 'effect_reward': None,
                  'strict_success_reward': None, 'no_op_penalty': 0.}
    terminal = {'failed', 'rejected', 'parse_error', 'policy_violation', 'truncated'}
    if execution.get('status') in terminal and confirmed_failure:
        components.update(execution_reward=0., effect_reward=0., strict_success_reward=0.)
        return {'status': 'known_execution_failure' if format_pass is not None else 'format_pending',
                'reward': format_reward, 'strict_pass': False, 'components': components}
    if execution.get('status') != 'passed' or not execution.get('output'):
        return {'status': 'execution_pending', 'reward': None, 'strict_pass': None, 'components': components}
    if format_pass is not True:
        return {'status': 'format_execution_conflict', 'reward': None, 'strict_pass': None, 'components': components}
    components['execution_reward'] = REWARD_WEIGHTS['execution']
    if judge is None:
        return {'status': 'judge_pending', 'reward': None, 'strict_pass': None, 'components': components}
    if (not all(type(judge.get(k)) in (int, float) and math.isfinite(judge[k])
                and 1 <= judge[k] <= 5 for k in DIMENSIONS)
            or type(judge.get('target_extent_complete')) is not bool):
        return {'status': 'judge_pending', 'reward': None, 'strict_pass': None, 'components': components}
    strict = all(judge[k] >= 4 for k in DIMENSIONS) and judge['target_extent_complete'] is True
    quality = statistics.mean((judge[k]-1)/4 for k in DIMENSIONS)
    instruction_gate = (judge['instruction_adherence']-1)/4
    strict = strict and not no_op
    components.update(effect_reward=0. if no_op else REWARD_WEIGHTS['continuous_effect'] * instruction_gate * quality,
                      strict_success_reward=REWARD_WEIGHTS['strict_success'] * strict,
                      no_op_penalty=REWARD_WEIGHTS['no_op_penalty'] if no_op else 0.)
    reward = 0. if no_op else sum(components[k] for k in
        ('format_reward','execution_reward','effect_reward','strict_success_reward'))
    return {'status': 'judged', 'reward': float(reward), 'strict_pass': strict,
            'instruction_gate': instruction_gate, 'continuous_quality': quality, 'no_op': no_op,
            'components': components}


def group_statistics(outcomes, group_size=8, epsilon=1e-4):
    if len(outcomes) != group_size:
        raise ValueError('Incomplete rollout group')
    rewards = [r.get('reward') for r in outcomes]
    if any(v is None for v in rewards):
        return {'eligible': False, 'reason': 'pending_outcomes', 'rewards': rewards,
                'reward_std': None, 'advantages': None}
    if not all(type(v) in (int, float) and math.isfinite(v) and 0 <= v <= 1 for v in rewards):
        raise ValueError('Invalid reward value')
    std = statistics.pstdev(rewards)
    mean = statistics.mean(rewards)
    return {'eligible': std >= 1e-6, 'reason': 'nonzero_variance' if std >= 1e-6 else 'equal_rewards',
            'rewards': rewards, 'reward_mean': mean, 'reward_std': std,
            'advantages': [(v-mean)/(std+epsilon) for v in rewards] if std >= 1e-6 else None}


def reward_telemetry(outcomes):
    """Report known counts and complete component means without filling unknowns."""
    if len(outcomes) != 8:
        raise ValueError('Reward telemetry requires the complete sampled group')
    components = [o['components'] for o in outcomes]
    result = {'sampled_candidates': 8,
              'pending_samples': sum(o.get('reward') is None for o in outcomes),
              'format_passes': sum(c.get('format_pass') is True for c in components),
              'valid_output_count': sum(c.get('execution_reward') == .05 for c in components),
              'strict_successes': sum(o.get('strict_pass') is True for o in outcomes)}
    for name in ['format_reward', 'execution_reward', 'effect_reward', 'strict_success_reward']:
        values = [c.get(name) for c in components]
        result['mean_' + name] = sum(values) / 8 if all(v is not None for v in values) else None
    return result


def validate_rollout_identity(rollout, task, policy_version, prompt_ids, sampling=SAMPLING):
    if (rollout.get('task_id') != task['id']
            or rollout.get('source_sha256') != task['source_sha256']
            or rollout.get('policy_version') != policy_version
            or rollout.get('prompt_token_ids') != prompt_ids
            or rollout.get('sampling') != sampling):
        raise ValueError('Rollout source, policy or probability contract mismatch')
    ids = rollout.get('token_ids')
    probabilities = rollout.get('sampled_logprobs')
    if not ids or len(ids) != len(probabilities or []):
        raise ValueError('Missing sampled token probabilities')
    if not all(type(i) is int and i >= 0 for i in ids):
        raise ValueError('Invalid sampled tokens')
    if not all(type(v) in (int, float) and math.isfinite(v) and v <= 1e-6 for v in probabilities):
        raise ValueError('Invalid sampled log probabilities')
    return len(ids)
