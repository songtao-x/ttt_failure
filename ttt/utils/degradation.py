"""Degradation detection for the until-correct TTT loop.

The NL-update loop on failed rollouts can drive the model into a collapse where
it emits near-uniform tokens (top1_p ≈ 0). At that point further updates only
make things worse. We detect this from the rollout text itself and signal the
caller to stop training while the last good adapter is still on disk.

Heuristic (per the project owner's spec):
  - A rollout is "degraded" if its text is too short OR contains too few tokens
    drawn from the {English letters/digits, math/LaTeX symbols, common
    punctuation} set.
  - An iteration is "degraded" if 3 of 4 rollouts are degraded.
  - On a degraded iteration, the caller should break BEFORE running the NL
    update so the previously-saved adapter remains the last good state.

The check is deliberately ASCII-centric: math/reasoning rollouts in this
codebase are almost entirely ASCII (LaTeX, English prose). The dominant
collapse mode is the model spilling into Asian-script / control-char garbage
once p_y has been driven near zero.
"""

from __future__ import annotations

DEFAULT_MIN_OK_RATIO = 0.90
DEFAULT_MIN_LEN = 20
DEFAULT_MIN_N_TOKENS = 50
DEFAULT_DEGRADED_THRESHOLD = 3  # of k=4 rollouts


def _is_ok_char(c: str) -> bool:
    """Classify one character as expected for math/English reasoning output."""
    if c.isascii() and (c.isprintable() or c in "\n\t\r "):
        return True
    cp = ord(c)
    # Greek (used inline in some math; e.g. α, π, θ when models render LaTeX).
    if 0x0370 <= cp <= 0x03FF:
        return True
    # Mathematical symbols block (∀∃∂∇∈∋∏∑√∞≠≤≥…).
    if 0x2200 <= cp <= 0x22FF:
        return True
    # General punctuation we sometimes see (em dash, en dash, smart quotes, …).
    if cp in (0x2010, 0x2011, 0x2012, 0x2013, 0x2014, 0x2018, 0x2019, 0x201C, 0x201D, 0x2026):
        return True
    return False


def is_degraded_text(
    text: str,
    *,
    n_tokens: int | None = None,
    min_ok_ratio: float = DEFAULT_MIN_OK_RATIO,
    min_len: int = DEFAULT_MIN_LEN,
    min_n_tokens: int = DEFAULT_MIN_N_TOKENS,
) -> bool:
    """Return True if ``text`` looks like collapsed-model output.

    Empty / very short outputs count as degraded (a coherent reasoning answer
    is rarely <20 chars). If ``n_tokens`` is provided, also flag rollouts
    with fewer than ``min_n_tokens`` tokens — a coherent math/reasoning
    response is essentially never below this length, so a short rollout that
    happens to grader-match is almost certainly the post-collapse
    "spit-the-gold-integer" failure mode rather than a real solution.
    Otherwise compute the fraction of "OK" chars (English/math/standard
    punctuation) and flag if it drops below ``min_ok_ratio``.
    """
    if not text or len(text) < min_len:
        return True
    if n_tokens is not None and n_tokens < min_n_tokens:
        return True
    n_ok = sum(1 for c in text if _is_ok_char(c))
    return (n_ok / len(text)) < min_ok_ratio


def iteration_degraded(
    rollout_texts: list[str],
    *,
    rollout_n_tokens: list[int] | None = None,
    threshold: int = DEFAULT_DEGRADED_THRESHOLD,
    **kwargs,
) -> tuple[bool, list[bool]]:
    """Decide whether a (k-rollout) iteration is degraded.

    Returns (is_degraded, per_rollout_flags). The iteration is degraded when
    at least ``threshold`` of the rollouts are individually degraded.
    If ``rollout_n_tokens`` is provided, the per-rollout token count is
    forwarded to ``is_degraded_text`` so the tokens<min_n_tokens check fires.
    """
    if rollout_n_tokens is not None:
        flags = [
            is_degraded_text(t, n_tokens=n, **kwargs)
            for t, n in zip(rollout_texts, rollout_n_tokens)
        ]
    else:
        flags = [is_degraded_text(t, **kwargs) for t in rollout_texts]
    return (sum(flags) >= threshold, flags)
