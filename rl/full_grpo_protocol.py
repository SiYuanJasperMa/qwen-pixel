"""Frozen full-parameter GRPO outcome rules; pending evidence never becomes zero."""
import math
import statistics

VERSION = 'full27_source_only_continuous_grpo_v1'
DIMENSIONS = ('instruction_adherence', 'preservation', 'visual_quality', 'target_extent_score')
JUDGE_PROTOCOL = 'paper_gpt56sol_two_image_low_v3'
SAMPLING = {'temperature': .8, 'top_p': 1., 'top_k': -1,
            'repetition_penalty': 1., 'max_tokens': 6144,
            'logprobs_mode': 'processed_logprobs'}


def outcome_reward(execution, judge=None, *, confirmed_failure=False, no_op=False):
    terminal = {'failed', 'rejected', 'parse_error', 'policy_violation', 'truncated'}
    if execution.get('status') in terminal and confirmed_failure:
        return {'status': 'known_execution_failure', 'reward': 0., 'strict_pass': False}
    if execution.get('status') != 'passed' or not execution.get('output'):
        return {'status': 'execution_pending', 'reward': None, 'strict_pass': None}
    if judge is None:
        return {'status': 'judge_pending', 'reward': None, 'strict_pass': None}
    if (not all(type(judge.get(k)) in (int, float) and math.isfinite(judge[k])
                and 1 <= judge[k] <= 5 for k in DIMENSIONS)
            or type(judge.get('target_extent_complete')) is not bool):
        return {'status': 'judge_pending', 'reward': None, 'strict_pass': None}
    strict = all(judge[k] >= 4 for k in DIMENSIONS) and judge['target_extent_complete'] is True
    quality = statistics.mean((judge[k]-1)/4 for k in DIMENSIONS)
    instruction_gate = (judge['instruction_adherence']-1)/4
    reward = 0. if no_op else .8 * instruction_gate * quality + .2 * strict
    return {'status': 'judged', 'reward': float(reward), 'strict_pass': strict,
            'instruction_gate': instruction_gate, 'continuous_quality': quality, 'no_op': no_op}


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
