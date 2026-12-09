import math

import pytest

from ttt.ttt.adaptive_control import EntropyAlphaController, EntropyShapeController


def _controller(**overrides):
    kwargs = {
        "target_ratio": 1.2,
        "ema_rate": 1.0,
        "gain": 0.5,
        "deadband": 0.0,
        "tau_init": 1.0,
        "tau_max": 4.0,
    }
    kwargs.update(overrides)
    return EntropyShapeController(**kwargs)


def _alpha_controller(**overrides):
    kwargs = {
        "target_low": 1.5,
        "target_high": 2.0,
        "ema_rate": 0.2,
        "gain": 0.04,
        "alpha_init": 0.3,
        "alpha_min": 0.2,
        "alpha_max": 0.6,
        "max_step_up": 0.02,
        "max_step_down": 0.01,
        "saturation_patience": 32,
    }
    kwargs.update(overrides)
    return EntropyAlphaController(**kwargs)


def test_first_observation_sets_baseline_and_increases_tau_toward_target():
    ctl = _controller()

    state = ctl.observe(2.0)

    assert state["entropy_baseline"] == pytest.approx(2.0)
    assert state["entropy_ema"] == pytest.approx(2.0)
    assert state["effective_support_ratio"] == pytest.approx(1.0)
    assert state["tau"] == pytest.approx(math.exp(0.5 * math.log(1.2)))


def test_observation_above_target_decreases_tau():
    ctl = _controller(gain=1.0)
    first = ctl.observe(2.0)

    state = ctl.observe(2.0 + math.log(2.0))

    assert state["tau"] < first["tau"]
    assert state["tau"] == pytest.approx(1.0)


def test_deadband_holds_tau_constant():
    ctl = _controller(deadband=0.05)
    ctl.observe(2.0)
    before = ctl.tau

    state = ctl.observe(2.0 + math.log(1.2) - 0.01)

    assert state["in_deadband"] is True
    assert state["tau"] == pytest.approx(before)


def test_tau_is_clipped_to_configured_bounds():
    high = _controller(target_ratio=100.0, gain=10.0, tau_max=2.0)
    assert high.observe(1.0)["tau"] == pytest.approx(2.0)

    low = _controller(tau_init=2.0, gain=10.0)
    low.observe(1.0)
    assert low.observe(10.0)["tau"] == pytest.approx(1.0)


def test_state_round_trip_restores_next_update_exactly():
    original = _controller(ema_rate=0.2)
    original.observe(2.0)
    original.observe(2.1)

    restored = _controller(ema_rate=0.2)
    restored.load_state_dict(original.state_dict())

    assert restored.observe(2.2) == pytest.approx(original.observe(2.2))


def test_restore_rejects_changed_controller_hyperparameters():
    original = _controller(ema_rate=0.2)
    original.observe(2.0)
    changed = _controller(ema_rate=0.3)

    with pytest.raises(ValueError, match="ema_rate"):
        changed.load_state_dict(original.state_dict())


@pytest.mark.parametrize(
    "kwargs",
    [
        {"target_ratio": 0.0},
        {"ema_rate": 0.0},
        {"ema_rate": 1.1},
        {"gain": -0.1},
        {"deadband": -0.1},
        {"tau_init": 0.9},
        {"tau_max": 0.9},
        {"tau_init": 5.0, "tau_max": 4.0},
    ],
)
def test_invalid_controller_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        _controller(**kwargs)


def test_alpha_controller_starts_from_approved_alpha():
    assert _alpha_controller().alpha == pytest.approx(0.3)


def test_a_equal_one_raises_alpha_by_expected_amount():
    state = _alpha_controller().observe(0.0)

    assert state["effective_support_ratio"] == pytest.approx(1.0)
    assert state["step"] == pytest.approx(0.04 * math.log(1.5))
    assert state["alpha_before"] == pytest.approx(0.3)
    assert state["alpha"] == pytest.approx(0.3 + 0.04 * math.log(1.5))


def test_large_deficit_is_limited_by_max_step_up():
    state = _alpha_controller(ema_rate=1.0).observe(math.log(0.5))
    assert state["step"] == pytest.approx(0.02)


def test_large_excess_is_limited_by_max_step_down():
    state = _alpha_controller(alpha_init=0.5, ema_rate=1.0).observe(math.log(4.0))
    assert state["step"] == pytest.approx(-0.01)


@pytest.mark.parametrize("ratio", [1.5, 1.7, 2.0])
def test_target_band_holds_alpha(ratio):
    state = _alpha_controller(ema_rate=1.0).observe(math.log(ratio))
    assert state["step"] == pytest.approx(0.0)
    assert state["alpha"] == pytest.approx(0.3)


def test_alpha_controller_clips_applied_step_at_alpha_bounds():
    high = _alpha_controller(alpha_init=0.59, ema_rate=1.0)
    high_state = high.observe(math.log(0.5))
    assert high_state["raw_step"] > 0.02
    assert high_state["step"] == pytest.approx(0.01)
    assert high_state["alpha"] == pytest.approx(0.6)

    low = _alpha_controller(alpha_init=0.205, ema_rate=1.0)
    low_state = low.observe(math.log(4.0))
    assert low_state["raw_step"] < -0.01
    assert low_state["step"] == pytest.approx(-0.005)
    assert low_state["alpha"] == pytest.approx(0.2)


def test_persistent_saturation_triggers_at_patience_and_resets_in_band():
    controller = _alpha_controller(alpha_init=0.6, ema_rate=1.0)

    for _ in range(31):
        state = controller.observe(0.0)
        assert state["persistent_saturation"] is False
    state = controller.observe(0.0)
    assert state["saturation_steps"] == 32
    assert state["persistent_saturation"] is True

    reset = controller.observe(math.log(1.7))
    assert reset["saturation_steps"] == 0
    assert reset["persistent_saturation"] is False


def test_alpha_controller_state_round_trip_restores_next_update_exactly():
    original = _alpha_controller()
    original.observe(0.0)
    original.observe(math.log(1.2))

    restored = _alpha_controller()
    restored.load_state_dict(original.state_dict())

    assert restored.observe(math.log(2.5)) == pytest.approx(
        original.observe(math.log(2.5))
    )


def test_alpha_restore_rejects_changed_controller_hyperparameters():
    original = _alpha_controller()
    original.observe(0.0)
    changed = _alpha_controller(gain=0.05)

    with pytest.raises(ValueError, match="gain"):
        changed.load_state_dict(original.state_dict())


@pytest.mark.parametrize(
    "kwargs",
    [
        {"target_low": 0.0},
        {"target_high": 1.0},
        {"target_low": 2.0, "target_high": 2.0},
        {"ema_rate": 0.0},
        {"ema_rate": 1.1},
        {"gain": 0.0},
        {"alpha_min": 0.0},
        {"alpha_max": 1.0},
        {"alpha_min": 0.7, "alpha_max": 0.6},
        {"alpha_init": 0.1},
        {"alpha_init": 0.7},
        {"max_step_up": -0.1},
        {"max_step_down": -0.1},
        {"saturation_patience": 0},
    ],
)
def test_invalid_alpha_controller_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        _alpha_controller(**kwargs)


@pytest.mark.parametrize(
    "state_update,match",
    [
        ({"alpha": float("nan")}, "alpha"),
        ({"alpha": 0.1}, "alpha"),
        ({"entropy_delta_ema": float("inf")}, "entropy"),
        ({"saturation_steps": -1}, "saturation"),
    ],
)
def test_alpha_restore_rejects_invalid_dynamic_state(state_update, match):
    controller = _alpha_controller()
    controller.observe(0.0)
    state = controller.state_dict()
    state.update(state_update)

    with pytest.raises(ValueError, match=match):
        _alpha_controller().load_state_dict(state)
