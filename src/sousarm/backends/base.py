"""Abstract backend interface for local MuJoCo, Cyberwave playground/sim, and live SO-101."""

from abc import ABC, abstractmethod
import numpy as np


class RobotBackend(ABC):
    @abstractmethod
    def get_joints_deg(self) -> dict[str, float]:
        """Return measured joint positions in degrees using canonical logical names."""

    @abstractmethod
    def set_joints_deg(self, targets_deg: dict[str, float]) -> None:
        """Command joint targets in degrees."""

    @abstractmethod
    def get_overhead_frame(self) -> np.ndarray | None:
        """Return BGR (H, W, 3) frame from overhead camera, or None if unavailable."""

    @abstractmethod
    def emit_alert(self, name: str, description: str, severity: str = "critical") -> None:
        """Publish a safety alert."""

    @abstractmethod
    def close(self) -> None:
        """Cleanly release hardware/simulation resources (e.g., stop cloud sim)."""
