"""Pure helpers for paired query/null-query token diagnostics (natural logs)."""
from __future__ import annotations
from decimal import Decimal, ROUND_FLOOR
import math
import re

GATES = ('entropy20', 'entropy20_p95', 'lowprob20', 'query_positive', 'query_top20')
MATH_SUFFIX = '\nPlease reason step by step, and put your final answer within\\boxed{}.'
CODE_HEADER = ('You are an expert Python programmer. Solve the following problem. '
               'Wrap your final answer in a single ```python ... ``` code block.\n\n')


def null_query_prompt(prompt: str, replacement: str = '') -> str:
    """Remove one Qwen question; retain wrappers, system, generic task instructions.

    This is a prompt intervention, not a marginal over possible questions.
    Unknown or multi-turn formats fail rather than silently invent a baseline.
    """
    matches = list(re.finditer(r'(<\|im_start\|>user\n)(.*?)(<\|im_end\|>)', prompt, re.S))
    if len(matches) != 1:
        raise ValueError('Diagnostic requires exactly one Qwen chat user message')
    match = matches[0]
    content = match.group(2)
    if content.endswith(MATH_SUFFIX):
        preserved = replacement + MATH_SUFFIX
    elif content.startswith(CODE_HEADER):
        preserved = CODE_HEADER + replacement
    else:
        preserved = replacement
    return prompt[:match.start(2)] + preserved + prompt[match.end(2):]


def gate_masks(entropy, logp, delta, fraction=.2, max_prob=.95):
    """Exact floor(f*N) gates; ties prefer earlier positions, matching training.

    Historical entropy ranks p<=.95 candidates. Query top20 ranks positive d.
    Both budgets use all generated tokens, including special response tokens.
    """
    n = len(logp)
    if len(entropy) != n or len(delta) != n:
        raise ValueError('Metric arrays must have equal lengths')
    if not 0 < fraction <= 1 or not 0 <= max_prob <= 1:
        raise ValueError('Invalid fraction or cutoff')
    if any(not math.isfinite(v) for a in (entropy, logp, delta) for v in a):
        raise ValueError('Metrics must be finite')
    k = int((Decimal(str(fraction))*n).to_integral_value(rounding=ROUND_FLOOR))

    def rank(values, eligible, descending=True):
        order = sorted((i for i in range(n) if eligible[i]),
                       key=lambda i: (-values[i] if descending else values[i], i))
        chosen = set(order[:k])
        return [i in chosen for i in range(n)]

    all_tokens, positive = [True]*n, [d > 0 for d in delta]
    return {'entropy20': rank(entropy, all_tokens),
            'entropy20_p95': rank(entropy, [math.exp(p) <= max_prob for p in logp]),
            'lowprob20': rank(logp, all_tokens, False), 'query_positive': positive,
            'query_top20': rank(delta, positive)}


def smo_coefficients(logp, delta):
    """Unclipped own sampled-logit derivatives, alpha=.5, tau=1, null detached."""
    p = math.exp(logp)
    r = 1/(1+math.exp(-delta)) if delta >= 0 else math.exp(delta)/(1+math.exp(delta))
    return .5*(math.sqrt(p)+p), .5*(math.sqrt(r)+r)*(1-p)


def summarize_tokens(rows):
    n, gates, overlaps = len(rows), {}, {}
    for gate in GATES:
        chosen = [r for r in rows if r[gate]]
        count = len(chosen)
        gates[gate] = {'count': count, 'fraction': count/n if n else 0.}
        for metric in ('entropy', 'p_context', 'p_null', 'delta_logp',
                       'smo_coefficient', 'delta_smo_coefficient'):
            total = sum(r[metric] for r in chosen)
            gates[gate]['mean_'+metric] = total/count if count else None
            if metric.endswith('coefficient'):
                gates[gate]['sum_'+metric] = total
    for ia, a in enumerate(GATES):
        for b in GATES[ia+1:]:
            intersection = sum(r[a] and r[b] for r in rows)
            union = sum(r[a] or r[b] for r in rows)
            overlaps[a+'__'+b] = {'intersection': intersection, 'union': union,
                'jaccard': intersection/union if union else None,
                'intersection_over_a': intersection/gates[a]['count'] if gates[a]['count'] else None,
                'intersection_over_b': intersection/gates[b]['count'] if gates[b]['count'] else None}
    return {'n_tokens': n, 'gates': gates, 'overlaps': overlaps}


def contrast_examples(rows, limit=6, radius=8):
    categories = {
        'entropy_only_vs_lowprob': (lambda r: r['entropy20'] and not r['lowprob20'], 'entropy'),
        'lowprob_only_vs_entropy': (lambda r: r['lowprob20'] and not r['entropy20'], 'surprisal'),
        'query_only_vs_both': (lambda r: r['query_top20'] and not r['entropy20'] and not r['lowprob20'], 'delta_logp'),
        'entropy_not_query': (lambda r: r['entropy20'] and not r['query_top20'], 'entropy'),
        'lowprob_not_query': (lambda r: r['lowprob20'] and not r['query_top20'], 'surprisal')}
    result = {}
    for name, (predicate, rank) in categories.items():
        candidates = sorted((r for r in rows if predicate(r)), key=lambda r: (-r[rank], r['position']))
        selected = []
        for row in candidates:
            if any(abs(row['position']-s['position']) <= radius for s in selected):
                continue
            pos = row['position']
            window = ''.join(r['token_text'] if r['position'] != pos else '⟦'+r['token_text']+'⟧'
                             for r in rows[max(0,pos-radius):pos+radius+1])
            selected.append(dict(row, window=window))
            if len(selected) == limit:
                break
        result[name] = selected
    return result
