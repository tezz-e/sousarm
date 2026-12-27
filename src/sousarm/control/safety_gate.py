"""Deterministic safety gate: joint clamping, speed ramping, and pot rim Z-clearance."""

from dataclasses import dataclass

from sousarm.config import SafetyConfig, WorkspaceConfig


@dataclass(frozen=True)
class ClampedCommand:
    joints_deg: dict[str, float]
    was_clamped: bool
    was_rate_limited: bool


class SafetyGate:
    """Hard deterministic gate between planner/policy and robot joints."""

    def __init__(self, safety: SafetyConfig | None = None, workspace: WorkspaceConfig | None = None) -> None:
        self.safety = safety or SafetyConfig()
        self.workspace = workspace or WorkspaceConfig()

    def clamp_and_ramp(
        self,
        current_deg: dict[str, float],
        target_deg: dict[str, float],
        dt: float,
        knob_mode: bool = False,
    ) -> ClampedCommand:
        max_rate = self.safety.max_knob_deg_per_s if knob_mode else self.safety.max_transit_deg_per_s
        max_step = max(0.0, max_rate * dt)
        out: dict[str, float] = {}
        clamped = False
        rate_limited = False

        for name, raw_val in target_deg.items():
            val = float(raw_val)
            if name in self.safety.joint_limits_deg:
                lo, hi = self.safety.joint_limits_deg[name]
                if val < lo:
                    val = lo
                    clamped = True
                elif val > hi:
                    val = hi
                    clamped = True

            if name in current_deg and max_step > 0.0:
                cur = float(current_deg[name])
                delta = val - cur
                if abs(delta) > max_step + 1e-9:
                    val = cur + (max_step if delta > 0 else -max_step)
                    rate_limited = True
            out[name] = val

        return ClampedCommand(joints_deg=out, was_clamped=clamped, was_rate_limited=rate_limited)

    def check_lateral_move_allowed(self, current_xyz: tuple[float, float, float], target_xyz: tuple[float, float, float]) -> bool:
        """Forbid lateral motion near/inside pot unless above safe Z-clearance."""
        px, py = self.workspace.pot_center_xy
        safe_r = self.workspace.pot_outer_radius + 0.025
        z_ok = current_xyz[2] >= self.workspace.z_clearance - 1e-3 and target_xyz[2] >= self.workspace.z_clearance - 1e-3
        if z_ok:
            return True

        dx1, dy1 = current_xyz[0] - px, current_xyz[1] - py
        dx2, dy2 = target_xyz[0] - px, target_xyz[1] - py
        near_pot = (dx1 * dx1 + dy1 * dy1) ** 0.5 < safe_r or (dx2 * dx2 + dy2 * dy2) ** 0.5 < safe_r
        if not near_pot:
            return True

        # Pure vertical moves above/inside pot center are allowed.
        lateral_delta = ((target_xyz[0] - current_xyz[0]) ** 2 + (target_xyz[1] - current_xyz[1]) ** 2) ** 0.5
        return lateral_delta <= 0.045
