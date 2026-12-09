import torch
import pytest

from ttt.ttt.nl_loss import (
    adaptive_redistribution_loss,
    nl_flatten_loss,
    nl_loss,
    same_context_entropy_delta,
)


def test_nl_loss_stays_finite_for_confident_bf16_token():
    logits = torch.tensor([[[0.0, 40.0], [0.0, 40.0]]], dtype=torch.bfloat16)
    labels = torch.tensor([[1, 1]])
    mask = torch.ones(1, 2)
    weights = torch.ones(1)

    loss, info = nl_loss(logits, labels, mask, weights, prob_clip=1e-6)

    assert torch.isfinite(loss)
    assert torch.isfinite(torch.tensor(info["ul_mean_masked"]))


def _adaptive_inputs():
    policy = torch.tensor(
        [[[3.0, 2.0, 1.0, 0.0, -1.0, -2.0]]],
        dtype=torch.float64,
        requires_grad=True,
    )
    reference = torch.tensor(
        [[[3.0, -2.0, -1.0, 2.0, 1.0, 0.0]]],
        dtype=torch.float64,
    )
    labels = torch.tensor([[0]])
    mask = torch.ones(1, 1, dtype=torch.float64)
    weights = torch.ones(1, dtype=torch.float64)
    return policy, reference, labels, mask, weights


def _adaptive_loss(policy, reference, labels, mask, weights, **overrides):
    kwargs = {
        "variant": "adaptive_flatten",
        "tau": 1.0,
        "delta": 0.2,
        "pool_mass": 1.0,
        "pool_min_tokens": 2,
        "pool_max_tokens": 3,
        "chunk_size": 1,
    }
    kwargs.update(overrides)
    return adaptive_redistribution_loss(
        policy, reference, labels, mask, weights, **kwargs,
    )


def test_adaptive_pool_unions_policy_and_base_and_excludes_rejected_token():
    inputs = _adaptive_inputs()

    loss, info = _adaptive_loss(*inputs)
    loss.backward()
    grad = inputs[0].grad[0, 0]

    # policy top-3 = {0,1,2}; base top-3 = {0,3,4}; rejected token 0 is removed.
    assert info["pool_size_mean"] == pytest.approx(4.0)
    assert grad[0] > 0.0
    assert torch.all(grad[torch.tensor([1, 2, 3, 4])] < 0.0)
    assert grad[5] == pytest.approx(0.0, abs=1e-12)
    assert grad.sum() == pytest.approx(0.0, abs=1e-12)


def test_adaptive_flatten_has_exact_mass_transfer_gradient():
    policy, reference, labels, mask, weights = _adaptive_inputs()
    tau = 2.0
    delta = 0.2

    loss, _ = _adaptive_loss(
        policy, reference, labels, mask, weights,
        variant="adaptive_flatten", tau=tau, delta=delta,
    )
    loss.backward()

    p = policy.detach().softmax(dim=-1)[0, 0]
    candidate_ids = torch.tensor([1, 2, 3, 4])
    destination = (policy.detach()[0, 0, candidate_ids] / tau).softmax(dim=-1)
    mass = delta * p[0]
    expected = torch.zeros_like(p)
    expected[0] = mass
    expected[candidate_ids] = -mass * destination
    assert torch.allclose(policy.grad[0, 0], expected, atol=1e-12, rtol=1e-10)


def test_adaptive_nsr_preserves_nsr_rejected_token_gradient_magnitude():
    policy, reference, labels, mask, weights = _adaptive_inputs()

    loss, info = _adaptive_loss(
        policy, reference, labels, mask, weights,
        variant="adaptive_nsr", tau=1.0,
    )
    loss.backward()

    p_y = policy.detach().softmax(dim=-1)[0, 0, 0]
    assert policy.grad[0, 0, 0] == pytest.approx(float(1.0 - p_y), abs=1e-12)
    assert info["mass_mean_masked"] == pytest.approx(float(1.0 - p_y))
    assert policy.grad[0, 0].sum() == pytest.approx(0.0, abs=1e-12)


def test_destination_entropy_increases_with_tau():
    inputs_low = _adaptive_inputs()
    _, low = _adaptive_loss(*inputs_low, tau=1.0)
    inputs_high = _adaptive_inputs()
    _, high = _adaptive_loss(*inputs_high, tau=4.0)

    assert high["destination_entropy_mean"] > low["destination_entropy_mean"]


def test_pool_selection_does_not_exponentiate_dense_vocab_tensors(monkeypatch):
    inputs = _adaptive_inputs()
    vocab_size = inputs[0].shape[-1]
    dense_exp_shapes = []
    original_exp = torch.Tensor.exp

    def tracked_exp(tensor, *args, **kwargs):
        if tensor.ndim == 3 and tensor.shape[-1] == vocab_size:
            dense_exp_shapes.append(tuple(tensor.shape))
        return original_exp(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "exp", tracked_exp)
    _adaptive_loss(*inputs)

    assert dense_exp_shapes == []


def test_adaptive_path_does_not_materialize_dense_log_softmax(monkeypatch):
    def fail_log_softmax(*args, **kwargs):
        raise AssertionError("adaptive redistribution should operate on raw logits")

    monkeypatch.setattr("ttt.ttt.nl_loss.F.log_softmax", fail_log_softmax)
    loss, _ = _adaptive_loss(*_adaptive_inputs())

    assert torch.isfinite(loss)


@pytest.mark.parametrize(
    "overrides",
    [
        {"variant": "unknown"},
        {"tau": 0.9},
        {"delta": -0.1},
        {"delta": 1.1},
        {"pool_mass": 0.0},
        {"pool_mass": 1.1},
        {"pool_min_tokens": 0},
        {"pool_min_tokens": 4, "pool_max_tokens": 3},
    ],
)
def test_adaptive_loss_rejects_invalid_configuration(overrides):
    with pytest.raises((AssertionError, ValueError)):
        _adaptive_loss(*_adaptive_inputs(), **overrides)


def _entropy(logits):
    probabilities = logits.double().softmax(dim=-1)
    log_probabilities = logits.double().log_softmax(dim=-1)
    return -(probabilities * log_probabilities).sum(dim=-1)


def test_same_context_entropy_delta_is_zero_for_identical_logits():
    policy = torch.tensor(
        [[[2.0, 0.0, -1.0], [0.5, 0.0, -0.5]]], dtype=torch.float64,
    )
    mask = torch.ones(1, 2)

    delta = same_context_entropy_delta(policy, policy.clone(), mask, chunk_size=1)

    assert delta.shape == (1,)
    assert delta.dtype == torch.float32
    assert delta[0] == pytest.approx(0.0, abs=1e-7)


def test_uniform_policy_has_positive_delta_against_concentrated_reference():
    policy = torch.zeros(1, 1, 4, dtype=torch.float64)
    reference = torch.tensor([[[8.0, -8.0, -8.0, -8.0]]], dtype=torch.float64)

    delta = same_context_entropy_delta(policy, reference, torch.ones(1, 1))

    assert delta[0] > 0.0


def test_concentrated_policy_has_negative_delta_against_uniform_reference():
    policy = torch.tensor([[[8.0, -8.0, -8.0, -8.0]]], dtype=torch.float64)
    reference = torch.zeros(1, 1, 4, dtype=torch.float64)

    delta = same_context_entropy_delta(policy, reference, torch.ones(1, 1))

    assert delta[0] < 0.0


def test_same_context_entropy_delta_ignores_masked_positions():
    policy = torch.tensor(
        [[[0.0, 0.0], [20.0, -20.0], [1.0, -1.0]]], dtype=torch.float64,
    )
    reference = torch.tensor(
        [[[2.0, -2.0], [0.0, 0.0], [1.0, -1.0]]], dtype=torch.float64,
    )
    mask = torch.tensor([[1.0, 0.0, 1.0]])

    delta = same_context_entropy_delta(policy, reference, mask, chunk_size=2)
    expected = (_entropy(policy) - _entropy(reference))[[0], [0, 2]].mean()

    assert delta[0] == pytest.approx(float(expected), abs=1e-7)


def test_same_context_entropy_delta_returns_one_mean_per_rollout():
    policy = torch.tensor(
        [
            [[0.0, 0.0], [2.0, -2.0]],
            [[4.0, -4.0], [0.0, 0.0]],
        ],
        dtype=torch.float64,
    )
    reference = torch.zeros_like(policy)
    mask = torch.tensor([[1.0, 1.0], [1.0, 0.0]])

    delta = same_context_entropy_delta(policy, reference, mask, chunk_size=1)
    token_delta = _entropy(policy) - _entropy(reference)
    expected = torch.stack((token_delta[0].mean(), token_delta[1, 0]))

    assert delta.shape == (2,)
    assert torch.allclose(delta.double(), expected, atol=1e-7, rtol=0.0)


def test_same_context_entropy_delta_is_finite_float32_for_bfloat16():
    policy = torch.tensor([[[30.0, 0.0, -30.0]]], dtype=torch.bfloat16)
    reference = torch.zeros_like(policy)

    delta = same_context_entropy_delta(policy, reference, torch.ones(1, 1))

    assert delta.dtype == torch.float32
    assert torch.isfinite(delta).all()


def test_same_context_entropy_measurement_is_detached_from_policy_gradient():
    policy = torch.tensor(
        [[[1.0, 0.0, -1.0], [0.5, -0.5, 0.0]]], requires_grad=True,
    )
    reference = torch.zeros_like(policy)

    delta = same_context_entropy_delta(policy, reference, torch.ones(1, 2))

    assert delta.requires_grad is False
    assert policy.grad is None
    policy.square().sum().backward()
    assert torch.allclose(policy.grad, 2.0 * policy.detach())


def _flatten_inputs(seed=0, V=128):
    torch.manual_seed(seed)
    logits = (torch.randn(2, 5, V) * 3.0).requires_grad_(True)
    labels = torch.randint(0, V, (2, 5))
    return logits, labels, torch.ones(2, 5), torch.ones(2)


def test_flatten_default_still_differentiates_through_target():
    """The pre-2026-08-17 objective must be bit-identical by default.

    Existing run directories are only interpretable if the default path is
    unchanged, so this pins it rather than the new behavior.
    """
    logits, labels, mask, weights = _flatten_inputs()
    loss_default, _ = nl_flatten_loss(logits, labels, mask, weights, alpha=0.3)
    g_default, = torch.autograd.grad(loss_default, logits, retain_graph=True)
    loss_explicit, info = nl_flatten_loss(
        logits, labels, mask, weights, alpha=0.3, detach_target=False,
    )
    g_explicit, = torch.autograd.grad(loss_explicit, logits, retain_graph=True)

    assert torch.equal(g_default, g_explicit)
    assert info["detach_target"] is False


def test_flatten_detached_gradient_is_pure_transport():
    """With the target detached the CE gradient is exactly beta * (p - q)."""
    alpha, beta = 0.3, 0.3
    logits, labels, mask, weights = _flatten_inputs(seed=1)
    V = logits.shape[-1]

    loss_flat, info = nl_flatten_loss(
        logits, labels, mask, weights,
        alpha=alpha, beta=beta, detach_target=True,
    )
    g_flat, = torch.autograd.grad(loss_flat, logits, retain_graph=True)
    # beta=0 isolates the SMO term
    loss_smo, _ = nl_flatten_loss(
        logits, labels, mask, weights,
        alpha=alpha, beta=0.0, detach_target=True,
    )
    g_smo, = torch.autograd.grad(loss_smo, logits, retain_graph=True)

    log_p = torch.log_softmax(logits.detach(), dim=-1)
    p = log_p.exp()
    q = (1 - alpha) * torch.softmax((1 - alpha) * log_p, dim=-1) + alpha / V
    transport = beta * (p - q) / mask.sum(dim=1)[:, None, None] / weights.sum()

    assert torch.allclose(g_flat, g_smo + transport, atol=1e-6)
    assert info["detach_target"] is True


def test_flatten_detached_alpha_zero_is_exactly_smo():
    """alpha=0 must be a true off switch for the flattening term."""
    logits, labels, mask, weights = _flatten_inputs(seed=2)
    loss_zero, _ = nl_flatten_loss(
        logits, labels, mask, weights, alpha=0.0, beta=0.3, detach_target=True,
    )
    g_zero, = torch.autograd.grad(loss_zero, logits, retain_graph=True)
    loss_smo, _ = nl_flatten_loss(
        logits, labels, mask, weights, alpha=0.0, beta=0.0, detach_target=True,
    )
    g_smo, = torch.autograd.grad(loss_smo, logits, retain_graph=True)

    assert torch.allclose(g_zero, g_smo, atol=1e-7)


def test_flatten_alpha_zero_rejected_without_detach():
    """Undetached alpha=0 is entropy minimization, not a no-op; forbid it."""
    logits, labels, mask, weights = _flatten_inputs(seed=3)
    with pytest.raises(AssertionError):
        nl_flatten_loss(
            logits, labels, mask, weights, alpha=0.0, detach_target=False,
        )


def test_flatten_detached_is_monotone_in_alpha():
    """Higher alpha must mean a flatter policy after a step, at every alpha.

    This is the property the entropy controller assumes and the undetached
    objective violates below alpha ~ 0.4.
    """
    torch.manual_seed(7)
    V = 256
    base = torch.randn(V) * 6.0          # a peaked position
    entropies = []
    for alpha in (0.0, 0.2, 0.4, 0.6, 0.8):
        z = base.clone()
        for _ in range(30):
            z = z.detach().requires_grad_(True)
            logits = z.view(1, 1, V)
            loss, _ = nl_flatten_loss(
                logits, torch.zeros(1, 1, dtype=torch.long),
                torch.ones(1, 1), torch.ones(1),
                alpha=alpha, beta=0.3, detach_target=True,
            )
            g, = torch.autograd.grad(loss, z)
            z = z - 5.0 * g
        log_p = torch.log_softmax(z.detach(), dim=-1)
        entropies.append(float(-(log_p.exp() * log_p).sum()))

    assert all(a < b for a, b in zip(entropies, entropies[1:])), entropies
