"""Batch statistics for the failure-conditioned target.

Two quantities, both read off the K rejected rollouts of one TTT iteration:

  token_usage()  ->  phat_c(v), the empirical next-token distribution of the
                     rollouts sharing context c. Supplies the DIRECTION of the
                     update: which continuations the batch actually spent its
                     mass on. Computed from a trie over the completions, so
                     contexts are shared exactly where prefixes match; past the
                     divergence point n(c)=1 and phat_c = delta_y, which is the
                     single-sample case that recovers NL.

  mode_share()   ->  m_hat, the largest-mode share over the batch. Supplies the
                     mixing weight alpha via the escape-budget assignment
                     alpha = max(0, 1 - (1 - 1/N) / m_hat).

Both are cheap and CPU-only; no extra forward pass.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence

import numpy as np

_BOXED_RE = re.compile(r"\\boxed\{")


def extract_mode(text: str) -> str:
    """Failure-mode key for a rollout: its final \\boxed answer, normalized.

    Mirrors ``run_ttt_uc_kl._extract_mode`` exactly (pinned by a test) so the
    conditioned arm's mode accounting is comparable with the mode-weighted
    carving runs. Cheap lexical normalization suffices: a missed equivalence
    splits one mode into two, which only makes m_hat conservative.
    """
    last = None
    for m in _BOXED_RE.finditer(text):
        i = m.end()
        depth, j = 1, i
        while j < len(text) and depth:
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
            j += 1
        last = text[i:j - 1]
    if last is None:
        nums = re.findall(r"-?\d+(?:\.\d+)?", text[-300:])
        return f"num:{nums[-1]}" if nums else "(none)"
    s = last.replace(" ", "").replace("\\!", "").replace("\\,", "")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\ ", "")
    return s[:200]


def mode_share(texts: Sequence[str]) -> tuple[float, int, str]:
    """Largest-mode share of a batch of rejected rollouts.

    Returns (m_hat, n_modes, top_mode). With K rollouts, m_hat lives on the
    grid {1/K, ..., 1}; it is a coarse but unbiased-in-expectation estimate of
    the mass of the mode the policy is currently trapped in.
    """
    if not texts:
        raise ValueError("mode_share requires at least one rollout")
    counts = Counter(extract_mode(t or "") for t in texts)
    top_mode, top_count = counts.most_common(1)[0]
    return top_count / len(texts), len(counts), top_mode


def alpha_from_mode_share(m_hat: float, escape_budget: float) -> float:
    """alpha = max(0, 1 - (1 - 1/N) / m_hat)   (Eq. alpha-assignment).

    Mixing scales the current mode's mass by (1 - alpha), so the expected
    number of samples needed to leave it is 1 / (1 - (1-alpha) * m_hat).
    Bounding that by N and solving for alpha gives this assignment.

    Self-disabling (alpha = 0 once m_hat <= 1 - 1/N), bounded (alpha <= 1/N),
    and stateless -- recomputed from the current batch, no controller state.
    """
    if not m_hat > 0.0:
        raise ValueError(f"m_hat must be > 0, got {m_hat}")
    if not escape_budget >= 1.0:
        raise ValueError(f"escape_budget must be >= 1, got {escape_budget}")
    return max(0.0, 1.0 - (1.0 - 1.0 / escape_budget) / m_hat)


def token_usage(
    sequences: Sequence[Sequence[int]],
) -> tuple[list[np.ndarray], list[np.ndarray], int]:
    """Empirical next-token distribution at every visited context.

    Args:
        sequences: the K rejected completions as token-id lists. They share the
            prompt, so context identity is determined by the completion prefix.

    Returns:
        idx:  list of K arrays, ``idx[i]`` of shape (T_i, U) int64 -- the token
              ids observed at each context, right-padded with 0.
        val:  list of K arrays, ``val[i]`` of shape (T_i, U) float32 -- the
              matching phat values, right-padded with 0.0 so padded entries
              contribute nothing to any weighted sum.
        U:    the padded width, ``max`` distinct continuations at any visited
              context (<= K).

    ``idx[i][t]`` / ``val[i][t]`` describe the context *preceding* token t of
    rollout i, i.e. the distribution the policy is scored against when
    predicting ``sequences[i][t]``.
    """
    if not sequences:
        raise ValueError("token_usage requires at least one sequence")

    # Trie over completions. children[node][tok] -> child node id;
    # counts[node][tok] -> how many rollouts took tok at this context.
    children: list[dict[int, int]] = [{}]
    counts: list[Counter] = [Counter()]
    node_of: list[list[int]] = []

    for seq in sequences:
        node = 0
        nodes: list[int] = []
        for tok in seq:
            nodes.append(node)
            counts[node][tok] += 1
            nxt = children[node].get(tok)
            if nxt is None:
                children.append({})
                counts.append(Counter())
                nxt = len(children) - 1
                children[node][tok] = nxt
            node = nxt
        node_of.append(nodes)

    width = max((len(c) for c in counts), default=1)
    width = max(width, 1)

    idx_out: list[np.ndarray] = []
    val_out: list[np.ndarray] = []
    for nodes in node_of:
        T = len(nodes)
        idx = np.zeros((T, width), dtype=np.int64)
        val = np.zeros((T, width), dtype=np.float32)
        for t, node in enumerate(nodes):
            c = counts[node]
            total = sum(c.values())
            for u, (tok, n) in enumerate(c.items()):
                idx[t, u] = tok
                val[t, u] = n / total
        idx_out.append(idx)
        val_out.append(val)

    return idx_out, val_out, width
