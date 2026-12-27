"""Coupled thermal-fluid foam model driven by physical stove knob & spoon state."""

from dataclasses import dataclass

from sousarm.config import ThermalConfig


@dataclass
class ThermalState:
    foam_height_m: float = 0.025
    knob_normalized: float = 1.0  # 0.0 = OFF (0 deg), 1.0 = HIGH (90 deg)
    stir_tip_speed_mps: float = 0.0
    elapsed_s: float = 0.0


class ThermalFoamModel:
    """Integrates dh/dt = k_heat * theta_knob - k_dissipate - k_stir * min(v_stir, v_max)."""

    def __init__(self, config: ThermalConfig | None = None) -> None:
        self.cfg = config or ThermalConfig()
        self.state = ThermalState(foam_height_m=self.cfg.h_min)

    def reset(self, initial_height_m: float | None = None, knob_normalized: float = 1.0) -> ThermalState:
        h = self.cfg.h_min if initial_height_m is None else float(initial_height_m)
        self.state = ThermalState(
            foam_height_m=max(self.cfg.h_min, min(self.cfg.h_max, h)),
            knob_normalized=max(0.0, min(1.0, knob_normalized)),
            stir_tip_speed_mps=0.0,
            elapsed_s=0.0,
        )
        return self.state

    def step(self, dt: float, knob_normalized: float, stir_tip_speed_mps: float) -> float:
        """Advance foam height from actual MuJoCo knob angle & spoon tip speed inside pot."""
        theta = max(0.0, min(1.0, knob_normalized))
        v_eff = max(0.0, min(self.cfg.v_max, stir_tip_speed_mps))

        dh_dt = (
            self.cfg.k_heat * theta
            - self.cfg.k_dissipate
            - self.cfg.k_stir * v_eff
        )
        new_h = self.state.foam_height_m + dh_dt * dt
        new_h = max(self.cfg.h_min, min(self.cfg.h_max, new_h))

        self.state.foam_height_m = new_h
        self.state.knob_normalized = theta
        self.state.stir_tip_speed_mps = v_eff
        self.state.elapsed_s += dt
        return new_h

    @property
    def normalized_height(self) -> float:
        span = self.cfg.h_max - self.cfg.h_min
        if span <= 0:
            return 0.0
        return (self.state.foam_height_m - self.cfg.h_min) / span
