"""STS3215-style gripper current / stall-torque grasp contact detector.

Mirrors the real Feetech STS3215 / LeRobot heuristic for detecting when the
SO-101 gripper jaws physically clamp an object (like the stove knob fin):
- Torque / current proxy: ``est_current_ma = (|torque_nm| / 3.35) * 1500.0``
- Stall position error: ``stall_err_deg = max(0.0, q_actual_deg - q_cmd_deg)``
  (closing decreases gripper angle; when blocked by the 11 mm fin, actual
  angle stops above the commanded target and servo torque spikes).
"""

from __future__ import annotations

from dataclasses import dataclass

STS3215_STALL_TORQUE_NM = 3.35
STS3215_STALL_CURRENT_MA = 1500.0


@dataclass(frozen=True)
class GraspReading:
    torque_nm: float
    est_current_ma: float
    stall_err_deg: float
    contact_raw: bool
    grasp_confirmed: bool
    consecutive_contact_steps: int


class GraspContactDetector:
    """Debounced gripper force + jaw-stall contact detector."""

    def __init__(
        self,
        torque_thresh_nm: float = 0.60,
        stall_deg_thresh: float = 3.0,
        debounce_steps: int = 2,
    ) -> None:
        self.torque_thresh_nm = float(torque_thresh_nm)
        self.stall_deg_thresh = float(stall_deg_thresh)
        self.debounce_steps = int(debounce_steps)
        self._consecutive = 0

    def reset(self) -> None:
        self._consecutive = 0

    def update(self, torque_nm: float, q_actual_deg: float, q_cmd_deg: float) -> GraspReading:
        t_abs = abs(float(torque_nm))
        est_current_ma = (t_abs / STS3215_STALL_TORQUE_NM) * STS3215_STALL_CURRENT_MA
        stall_err_deg = max(0.0, float(q_actual_deg) - float(q_cmd_deg))
        contact_raw = (t_abs >= self.torque_thresh_nm) and (stall_err_deg >= self.stall_deg_thresh)
        if contact_raw:
            self._consecutive += 1
        else:
            self._consecutive = 0
        return GraspReading(
            torque_nm=round(t_abs, 4),
            est_current_ma=round(est_current_ma, 1),
            stall_err_deg=round(stall_err_deg, 2),
            contact_raw=contact_raw,
            grasp_confirmed=(self._consecutive >= self.debounce_steps),
            consecutive_contact_steps=self._consecutive,
        )
