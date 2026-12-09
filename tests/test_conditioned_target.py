"""Tests for the failure-conditioned target (flatten / adaptive flatten)."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from ttt.ttt.batch_usage import (
    alpha_from_mode_share,
    extract_mode,
    mode_share,
    token_usage,
)
from ttt.ttt.nl_loss import conditioned_flatten_loss
from ttt.ttt.run_ttt_uc_kl_flatten import _build_batch


# --------------------------------------------------------------------------
# batch usage
# --------------------------------------------------------------------------

def test_token_usage_shares_prefixes_and_splits_at_divergence():
    seqs = [[1, 2, 3], [1, 2, 9], [1, 5, 5], [1, 2, 3]]
    idx, val, width = token_usage(seqs)

    def phat(i, t):
        return {int(idx[i][t, u]): float(val[i][t, u])
                for u in range(width) if val[i][t, u] > 0}

    assert phat(0, 0) == {1: 1.0}                      # all four take token 1
    assert phat(0, 1) == pytest.approx({2: 0.75, 5: 0.25})
    assert phat(0, 2) == pytest.approx({3: 2 / 3, 9: 1 / 3})
    # rollout 2 diverged at t=1 but shares the t=1 context with the others
    assert phat(2, 1) == pytest.approx({2: 0.75, 5: 0.25})
    # ... and is alone after it
    assert phat(2, 2) == {5: 1.0}
    assert width <= len(seqs)


def test_token_usage_single_rollout_is_a_delta():
    idx, val, width = token_usage([[4, 5, 6]])
    assert width == 1
    assert list(idx[0][:, 0]) == [4, 5, 6]
    assert np.allclose(val[0][:, 0], 1.0)


def test_token_usage_rows_are_normalised():
    seqs = [[1, 2], [1, 3], [1, 4], [2, 2]]
    _, val, _ = token_usage(seqs)
    for v in val:
        assert np.allclose(v.sum(axis=1), 1.0)


# --------------------------------------------------------------------------
# mode share -> alpha
# --------------------------------------------------------------------------

def test_extract_mode_matches_reference_implementation():
    from ttt.ttt.run_ttt_uc_kl import _extract_mode
    for case in [r"\boxed{\frac{1}{2}}", r"x=\boxed{ 42 }", "no box here 17",
                 r"\boxed{a}then\boxed{b}", ""]:
        assert extract_mode(case) == _extract_mode(case)


def test_mode_share_counts_the_largest_mode():
    m, n, top = mode_share([r"\boxed{4}"] * 6 + [r"\boxed{5}"] * 2)
    assert m == pytest.approx(0.75)
    assert n == 2
    assert top == "4"


def test_alpha_assignment_hits_the_escape_budget():
    """alpha must make E[samples to leave the mode] equal the budget."""
    for N in (2.0, 4.0, 8.0):
        for m in (0.6, 0.8, 0.95, 1.0):
            a = alpha_from_mode_share(m, N)
            if a > 0:
                assert 1.0 / (1.0 - (1.0 - a) * m) == pytest.approx(N, rel=1e-9)


def test_alpha_assignment_is_self_disabling_and_bounded():
    for N in (2.0, 4.0, 8.0):
        # a batch already spread past the budget needs no broadening
        assert alpha_from_mode_share(1.0 - 1.0 / N, N) == 0.0
        assert alpha_from_mode_share(0.5 * (1.0 - 1.0 / N), N) == 0.0
        # and alpha never exceeds 1/N
        assert alpha_from_mode_share(1.0, N) == pytest.approx(1.0 / N)
        for m in np.linspace(0.05, 1.0, 20):
            assert 0.0 <= alpha_from_mode_share(float(m), N) <= 1.0 / N + 1e-12


def test_alpha_increases_with_concentration():
    vals = [alpha_from_mode_share(m, 4.0) for m in (0.5, 0.7, 0.85, 1.0)]
    assert all(a <= b for a, b in zip(vals, vals[1:]))


# --------------------------------------------------------------------------
# loss
# --------------------------------------------------------------------------

def _q_alpha(p, uidx, uval, eta, alpha):
    phat = torch.zeros_like(p).scatter_add_(-1, uidx, uval)
    M = (p * phat).sum(-1, keepdim=True)
    q = p * (1 - eta * phat) / (1 - eta * M)
    return (1 - alpha) * q + alpha / p.shape[-1]


def _loss_inputs(seed=0, B=2, T=4, V=64, U=3):
    torch.manual_seed(seed)
    logits = (torch.randn(B, T, V) * 3.0).requires_grad_(True)
    labels = torch.randint(0, V, (B, T))
    uidx = torch.randint(0, V, (B, T, U))
    uval = torch.rand(B, T, U)
    uval = uval / uval.sum(-1, keepdim=True)
    return logits, labels, torch.ones(B, T), torch.ones(B), uidx, uval


@pytest.mark.parametrize("eta,alpha", [(1.0, 0.0), (1.0, 0.3), (0.5, 0.2),
                                       (0.0, 0.0), (1.0, 1.0)])
def test_conditioned_gradient_is_transport_to_target(eta, alpha):
    logits, labels, mask, w, uidx, uval = _loss_inputs()
    loss, _ = conditioned_flatten_loss(
        logits, labels, mask, w, uidx, uval, eta=eta, alpha=alpha,
    )
    g, = torch.autograd.grad(loss, logits)
    p = F.softmax(logits.detach(), -1)
    expect = (p - _q_alpha(p, uidx, uval, eta, alpha))
    expect = expect / mask.sum(1)[:, None, None] / w.sum()
    assert torch.allclose(g, expect, atol=1e-6)


def test_conditioned_gradient_sums_to_zero_over_vocab():
    logits, labels, mask, w, uidx, uval = _loss_inputs(seed=2)
    loss, _ = conditioned_flatten_loss(
        logits, labels, mask, w, uidx, uval, eta=1.0, alpha=0.3,
    )
    g, = torch.autograd.grad(loss, logits)
    assert g.sum(-1).abs().max() < 1e-6


def test_eta_zero_is_a_true_no_op():
    logits, labels, mask, w, uidx, uval = _loss_inputs(seed=3)
    loss, info = conditioned_flatten_loss(
        logits, labels, mask, w, uidx, uval, eta=0.0, alpha=0.0,
    )
    g, = torch.autograd.grad(loss, logits)
    assert g.abs().max() < 1e-7
    assert info["removed_mass_mean"] == pytest.approx(0.0, abs=1e-6)


def test_recovers_unlikelihood_exactly():
    """eta=1, alpha=0, n(c)=1 must reproduce the NL gradient."""
    torch.manual_seed(4)
    V, y = 128, 7
    logits = (torch.randn(1, 1, V) * 3.0).requires_grad_(True)
    uidx = torch.zeros(1, 1, 2, dtype=torch.long)
    uval = torch.zeros(1, 1, 2)
    uidx[0, 0, 0], uval[0, 0, 0] = y, 1.0

    loss, _ = conditioned_flatten_loss(
        logits, torch.tensor([[y]]), torch.ones(1, 1), torch.ones(1),
        uidx, uval, eta=1.0, alpha=0.0,
    )
    g, = torch.autograd.grad(loss, logits, retain_graph=True)
    nl = -torch.log1p(-F.softmax(logits, -1)[0, 0, y])
    g_nl, = torch.autograd.grad(nl, logits)
    assert torch.allclose(g, g_nl, atol=1e-6)


# --------------------------------------------------------------------------
# batch packing: usage must stay aligned with input_ids through trimming
# --------------------------------------------------------------------------

def _aligned(batch, prompt_len, comps, usage, max_seq_len):
    """Every completion position's usage row must match its own token."""
    ids, umask = batch["input_ids"], batch["mask"]
    uidx, uval = batch["usage_idx"], batch["usage_val"]
    checked = 0
    for i in range(ids.shape[0]):
        for q in range(ids.shape[1]):
            if umask[i, q] == 0:
                continue
            tok = int(ids[i, q])
            row = {int(uidx[i, q, u]): float(uval[i, q, u])
                   for u in range(uidx.shape[2]) if uval[i, q, u] > 0}
            # the token actually emitted here must appear in its own context's
            # empirical distribution
            assert tok in row, (i, q, tok, row)
            checked += 1
    assert checked > 0
    return checked


def test_build_batch_usage_alignment_no_trimming():
    prompt = [100, 101]
    comps = [[1, 2, 3, 4], [1, 2, 9, 9]]
    failed = [{"token_ids": c} for c in comps]
    usage = token_usage(comps)
    batch = _build_batch(failed, prompt, 64, torch.device("cpu"), usage=usage)
    assert batch["usage_idx"].shape[:2] == batch["input_ids"].shape
    _aligned(batch, len(prompt), comps, usage, 64)


def test_build_batch_usage_alignment_with_front_trim():
    """Completion is front-trimmed to fit; usage must be trimmed identically."""
    prompt = [100, 101, 102]
    comps = [list(range(1, 21)), list(range(1, 11)) + list(range(50, 60))]
    failed = [{"token_ids": c} for c in comps]
    usage = token_usage(comps)
    max_seq_len = 13                      # prompt 3 + at most 10 completion
    batch = _build_batch(
        failed, prompt, max_seq_len, torch.device("cpu"), usage=usage,
    )
    assert batch["input_ids"].shape[1] == max_seq_len
    _aligned(batch, len(prompt), comps, usage, max_seq_len)


def test_build_batch_usage_alignment_when_prompt_exceeds_budget():
    prompt = list(range(200, 210))
    comps = [[1, 2, 3], [1, 2, 4]]
    failed = [{"token_ids": c} for c in comps]
    usage = token_usage(comps)
    max_seq_len = 6                        # prompt alone is longer
    batch = _build_batch(
        failed, prompt, max_seq_len, torch.device("cpu"), usage=usage,
    )
    _aligned(batch, len(prompt), comps, usage, max_seq_len)


def test_build_batch_without_usage_is_unchanged():
    failed = [{"token_ids": [1, 2, 3]}]
    batch = _build_batch(failed, [100], 64, torch.device("cpu"))
    assert "usage_idx" not in batch and "usage_val" not in batch
