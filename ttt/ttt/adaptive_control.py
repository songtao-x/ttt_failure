"""Feedback control for adaptive probability-mass redistribution."""

from __future__ import annotations

import math
import sys
from typing import Any


class EntropyShapeController:
    """Control redistribution temperature from an entropy-support target.

    ``target_ratio`` is an effective-support ratio, so a value of 1.2 asks for
    ``exp(H_ema - H_baseline) == 1.2``. The first observation establishes the
    per-problem baseline and immediately produces the first bounded update.
    """

    def __init__(
        self,
        *,
        target_ratio: float = 1.2,
        ema_rate: float = 0.1,
        gain: float = 0.05,
        deadband: float = 0.02,
        tau_init: float = 1.0,
        tau_max: float = 4.0,
    ) -> None:
        if not math.isfinite(target_ratio) or target_ratio <= 0.0:
            raise ValueError("target_ratio must be finite and > 0")
        if not math.isfinite(ema_rate) or not 0.0 < ema_rate <= 1.0:
            raise ValueError("ema_rate must be in (0, 1]")
        if not math.isfinite(gain) or gain < 0.0:
            raise ValueError("gain must be finite and >= 0")
        if not math.isfinite(deadband) or deadband < 0.0:
            raise ValueError("deadband must be finite and >= 0")
        if not math.isfinite(tau_init) or tau_init < 1.0:
            raise ValueError("tau_init must be finite and >= 1")
        if not math.isfinite(tau_max) or tau_max < 1.0:
            raise ValueError("tau_max must be finite and >= 1")
        if tau_init > tau_max:
            raise ValueError("tau_init must be <= tau_max")

        self.target_ratio = float(target_ratio)
        self.ema_rate = float(ema_rate)
        self.gain = float(gain)
        self.deadband = float(deadband)
        self.tau_max = float(tau_max)
        self.tau = float(tau_init)
        self.entropy_baseline: float | None = None
        self.entropy_ema: float | None = None

    def observe(self, entropy: float) -> dict[str, float | bool]:
        """Observe one per-iteration entropy value and update ``tau``."""
        entropy = float(entropy)
        if not math.isfinite(entropy):
            raise ValueError("entropy observation must be finite")

        if self.entropy_baseline is None:
            self.entropy_baseline = entropy
            self.entropy_ema = entropy
        else:
            assert self.entropy_ema is not None
            self.entropy_ema = (
                (1.0 - self.ema_rate) * self.entropy_ema
                + self.ema_rate * entropy
            )

        assert self.entropy_ema is not None
        log_support_ratio = self.entropy_ema - self.entropy_baseline
        error = math.log(self.target_ratio) - log_support_ratio
        in_deadband = abs(error) <= self.deadband
        if not in_deadband:
            log_tau = math.log(self.tau) + self.gain * error
            self.tau = min(self.tau_max, max(1.0, math.exp(log_tau)))

        return {
            "tau": self.tau,
            "entropy_baseline": self.entropy_baseline,
            "entropy_ema": self.entropy_ema,
            "effective_support_ratio": math.exp(log_support_ratio),
            "error": error,
            "in_deadband": in_deadband,
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "target_ratio": self.target_ratio,
            "ema_rate": self.ema_rate,
            "gain": self.gain,
            "deadband": self.deadband,
            "tau_max": self.tau_max,
            "tau": self.tau,
            "entropy_baseline": self.entropy_baseline,
            "entropy_ema": self.entropy_ema,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore dynamic state after validating it against this controller."""
        for name in ("target_ratio", "ema_rate", "gain", "deadband", "tau_max"):
            if name not in state:
                raise ValueError(f"controller state is missing {name}")
            saved = float(state[name])
            configured = float(getattr(self, name))
            if not math.isclose(saved, configured, rel_tol=0.0, abs_tol=1e-12):
                raise ValueError(
                    f"restored {name}={saved} does not match configured "
                    f"{name}={configured}"
                )

        tau = float(state["tau"])
        baseline = state.get("entropy_baseline")
        ema = state.get("entropy_ema")
        if not 1.0 <= tau <= self.tau_max or not math.isfinite(tau):
            raise ValueError("restored tau is outside this controller's bounds")
        if (baseline is None) != (ema is None):
            raise ValueError("entropy baseline and EMA must both be set or unset")
        if baseline is not None:
            baseline = float(baseline)
            ema = float(ema)
            if not math.isfinite(baseline) or not math.isfinite(ema):
                raise ValueError("restored entropy state must be finite")
        self.tau = tau
        self.entropy_baseline = baseline
        self.entropy_ema = ema


class EntropyAlphaController:
    """Control fixed-flatten ``alpha`` from base-relative entropy feedback.

    Observations are per-iteration values of ``H(policy) - H(base)`` measured
    on identical rollout contexts. Their EMA is a log effective-support ratio;
    ``alpha`` is held inside the target band and adjusted outside it with
    asymmetric slew limits.
    """

    _FLOAT_CONFIG_FIELDS = (
        "target_low",
        "target_high",
        "ema_rate",
        "gain",
        "alpha_init",
        "alpha_min",
        "alpha_max",
        "max_step_up",
        "max_step_down",
    )

    def __init__(
        self,
        *,
        target_low: float,
        target_high: float,
        ema_rate: float,
        gain: float,
        alpha_init: float,
        alpha_min: float,
        alpha_max: float,
        max_step_up: float,
        max_step_down: float,
        saturation_patience: int,
    ) -> None:
        float_values = {
            "target_low": target_low,
            "target_high": target_high,
            "ema_rate": ema_rate,
            "gain": gain,
            "alpha_init": alpha_init,
            "alpha_min": alpha_min,
            "alpha_max": alpha_max,
            "max_step_up": max_step_up,
            "max_step_down": max_step_down,
        }
        for name, value in float_values.items():
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        if target_low <= 0.0 or target_high <= target_low:
            raise ValueError("targets must satisfy 0 < target_low < target_high")
        if not 0.0 < ema_rate <= 1.0:
            raise ValueError("ema_rate must be in (0, 1]")
        if gain <= 0.0:
            raise ValueError("gain must be > 0")
        if not 0.0 < alpha_min <= alpha_max < 1.0:
            raise ValueError("alpha bounds must satisfy 0 < alpha_min <= alpha_max < 1")
        if not alpha_min <= alpha_init <= alpha_max:
            raise ValueError("alpha_init must be inside the configured alpha bounds")
        if max_step_up < 0.0 or max_step_down < 0.0:
            raise ValueError("alpha slew limits must be >= 0")
        if (
            isinstance(saturation_patience, bool)
            or not isinstance(saturation_patience, int)
            or saturation_patience <= 0
        ):
            raise ValueError("saturation_patience must be a positive integer")

        self.target_low = float(target_low)
        self.target_high = float(target_high)
        self.ema_rate = float(ema_rate)
        self.gain = float(gain)
        self.alpha_init = float(alpha_init)
        self.alpha_min = float(alpha_min)
        self.alpha_max = float(alpha_max)
        self.max_step_up = float(max_step_up)
        self.max_step_down = float(max_step_down)
        self.saturation_patience = saturation_patience

        self.alpha = self.alpha_init
        self.entropy_delta_ema: float | None = None
        self.saturation_steps = 0

    def observe(self, delta_entropy: float) -> dict[str, float | int | bool]:
        """Observe one entropy delta and update alpha for the next iteration."""
        delta_entropy = float(delta_entropy)
        if not math.isfinite(delta_entropy):
            raise ValueError("entropy delta observation must be finite")

        if self.entropy_delta_ema is None:
            self.entropy_delta_ema = delta_entropy
        else:
            self.entropy_delta_ema = (
                (1.0 - self.ema_rate) * self.entropy_delta_ema
                + self.ema_rate * delta_entropy
            )

        log_low = math.log(self.target_low)
        log_high = math.log(self.target_high)
        if self.entropy_delta_ema < log_low:
            error = log_low - self.entropy_delta_ema
        elif self.entropy_delta_ema > log_high:
            error = log_high - self.entropy_delta_ema
        else:
            error = 0.0

        raw_step = self.gain * error
        bounded_step = min(self.max_step_up, max(-self.max_step_down, raw_step))
        alpha_before = self.alpha
        self.alpha = min(
            self.alpha_max,
            max(self.alpha_min, self.alpha + bounded_step),
        )
        applied_step = self.alpha - alpha_before

        saturated = self.alpha >= self.alpha_max and self.entropy_delta_ema < log_low
        self.saturation_steps = self.saturation_steps + 1 if saturated else 0
        persistent_saturation = self.saturation_steps >= self.saturation_patience
        effective_support_ratio = math.exp(
            min(self.entropy_delta_ema, math.log(sys.float_info.max))
        )

        return {
            "delta_entropy": delta_entropy,
            "entropy_delta_ema": self.entropy_delta_ema,
            "effective_support_ratio": effective_support_ratio,
            "error": error,
            "raw_step": raw_step,
            "step": applied_step,
            "alpha_before": alpha_before,
            "alpha": self.alpha,
            "saturated": saturated,
            "saturation_steps": self.saturation_steps,
            "persistent_saturation": persistent_saturation,
        }

    def state_dict(self) -> dict[str, Any]:
        state = {name: getattr(self, name) for name in self._FLOAT_CONFIG_FIELDS}
        state.update(
            {
                "saturation_patience": self.saturation_patience,
                "alpha": self.alpha,
                "entropy_delta_ema": self.entropy_delta_ema,
                "saturation_steps": self.saturation_steps,
            }
        )
        return state

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore dynamic state only when its controller config is identical."""
        for name in self._FLOAT_CONFIG_FIELDS:
            if name not in state:
                raise ValueError(f"controller state is missing {name}")
            saved = float(state[name])
            configured = float(getattr(self, name))
            if not math.isfinite(saved) or not math.isclose(
                saved, configured, rel_tol=0.0, abs_tol=1e-12
            ):
                raise ValueError(
                    f"restored {name}={saved} does not match configured "
                    f"{name}={configured}"
                )

        if state.get("saturation_patience") != self.saturation_patience:
            raise ValueError(
                "restored saturation_patience does not match configured "
                "saturation_patience"
            )

        try:
            alpha = float(state["alpha"])
            entropy_delta_ema = state["entropy_delta_ema"]
            saturation_steps = state["saturation_steps"]
        except KeyError as exc:
            raise ValueError(f"controller state is missing {exc.args[0]}") from exc

        if not math.isfinite(alpha) or not self.alpha_min <= alpha <= self.alpha_max:
            raise ValueError("restored alpha is outside this controller's bounds")
        if entropy_delta_ema is not None:
            entropy_delta_ema = float(entropy_delta_ema)
            if not math.isfinite(entropy_delta_ema):
                raise ValueError("restored entropy delta EMA must be finite")
        if (
            isinstance(saturation_steps, bool)
            or not isinstance(saturation_steps, int)
            or saturation_steps < 0
        ):
            raise ValueError("restored saturation_steps must be a non-negative integer")
        if entropy_delta_ema is None and saturation_steps != 0:
            raise ValueError("unobserved controller cannot have saturation steps")

        self.alpha = alpha
        self.entropy_delta_ema = entropy_delta_ema
        self.saturation_steps = saturation_steps
