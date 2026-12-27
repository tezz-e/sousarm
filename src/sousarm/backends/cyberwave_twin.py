"""Cyberwave SDK backend wrapper with documented gotchas baked in."""

from __future__ import annotations

import math
import os
from typing import Literal

import numpy as np
from dotenv import load_dotenv

from sousarm.backends.base import RobotBackend

CANONICAL_ORDER = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]


class CyberwaveTwinBackend(RobotBackend):
    """Connects the same control stack to Cyberwave playground, simulation, or live SO-101."""

    def __init__(
        self,
        mode: Literal["playground", "simulation", "live"] = "playground",
        robot_registry_id: str = "the-robot-studio/so101",
        camera_name: str = "overhead_cam",
        environment_id: str | None = None,
        twin_id: str | None = None,
    ) -> None:
        load_dotenv()
        if not os.getenv("CYBERWAVE_API_KEY"):
            raise RuntimeError("CYBERWAVE_API_KEY is missing from environment / .env")

        from cyberwave import Cyberwave
        from cyberwave.twin.capabilities import controllable_joint_names

        self.mode = mode
        self.camera_name = camera_name
        self.environment_id = environment_id
        self.cw = Cyberwave()
        self.cw.affect(mode, environment_id=environment_id)
        if twin_id:
            self.robot = self.cw.twin(twin_id=twin_id)
        else:
            self.robot = self.cw.twin(robot_registry_id, environment_id=environment_id)

        # Dynamically map canonical names -> actual catalog joint names (e.g., _1.._6).
        actual_names = list(controllable_joint_names(self.robot))
        if len(actual_names) != len(CANONICAL_ORDER):
            raise RuntimeError(f"Expected 6 SO-101 joints, got {actual_names}")
        self._to_actual = dict(zip(CANONICAL_ORDER, actual_names))
        self._to_canonical = dict(zip(actual_names, CANONICAL_ORDER))

    def get_joints_deg(self) -> dict[str, float]:
        # SDK get() returns radians; always convert to degrees.
        raw_rad = self.robot.joints.get()
        out: dict[str, float] = {}
        for actual, val_rad in raw_rad.items():
            if actual in self._to_canonical:
                out[self._to_canonical[actual]] = math.degrees(float(val_rad))
        return out

    def set_joints_deg(self, targets_deg: dict[str, float]) -> None:
        payload = {self._to_actual[k]: float(v) for k, v in targets_deg.items() if k in self._to_actual}
        # Always pass degrees=True (default in Cyberwave SDK is radians).
        self.robot.joints.set(payload, degrees=True)

    def get_overhead_frame(self) -> np.ndarray | None:
        if self.mode == "playground":
            # Playground is kinematic-only and cannot return sensor frames.
            return None
        cam = self.robot.cameras[self.camera_name]
        return cam.get_frame("numpy")

    def emit_alert(self, name: str, description: str, severity: str = "critical") -> None:
        # Cyberwave SDK takes `description=...` (NOT `message=...`) and `category` in {'technical', 'business'}.
        self.robot.alerts.create(
            name=name,
            description=description,
            alert_type="safety",
            severity=severity,
            category="technical",
            source_type="simulation" if self.mode != "live" else "live",
        )

    def close(self) -> None:
        if self.mode == "simulation" and self.environment_id:
            try:
                active = self.cw.environments.simulations.get_active(self.environment_id)
                if active is not None:
                    active.stop()
            except Exception:
                pass
