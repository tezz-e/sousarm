"""Deterministic state machine for SousArm101."""

from dataclasses import dataclass
from enum import Enum


class ArmState(str, Enum):
    IDLE_DOCKED = "IDLE_DOCKED"
    PICK_SPOON = "PICK_SPOON"
    STIRRING = "STIRRING"
    DOCK_SPOON = "DOCK_SPOON"
    EMERGENCY_SHUTOFF = "EMERGENCY_SHUTOFF"
    SAFE_HALT = "SAFE_HALT"


@dataclass
class StateSnapshot:
    state: ArmState = ArmState.IDLE_DOCKED
    holding_spoon: bool = False
    state_elapsed_s: float = 0.0
    alert_fired: bool = False
    reason: str = "startup"


class SousArmStateMachine:
    """Manages simmer stirring duty cycles and boil-over emergency shutoff transitions."""

    def __init__(self, stir_cycle_s: float = 25.0, rest_cycle_s: float = 180.0) -> None:
        self.stir_cycle_s = stir_cycle_s
        self.rest_cycle_s = rest_cycle_s
        self.snap = StateSnapshot()

    def _enter(self, new_state: ArmState, reason: str) -> ArmState:
        self.snap.state = new_state
        self.snap.state_elapsed_s = 0.0
        self.snap.reason = reason
        return new_state

    def trigger_remote_shutoff(self) -> ArmState:
        if self.snap.state == ArmState.SAFE_HALT:
            return self.snap.state
        return self._enter(ArmState.EMERGENCY_SHUTOFF, "remote_shutoff")

    def reset_from_halt(self) -> ArmState:
        self.snap.alert_fired = False
        return self._enter(ArmState.IDLE_DOCKED, "user_reset")

    def update(
        self,
        dt: float,
        foam_breach: bool,
        task_done: bool = False,
        spoon_grasped: bool | None = None,
    ) -> ArmState:
        self.snap.state_elapsed_s += dt
        if spoon_grasped is not None:
            self.snap.holding_spoon = spoon_grasped

        st = self.snap.state
        if st == ArmState.SAFE_HALT:
            return st

        if foam_breach and st != ArmState.EMERGENCY_SHUTOFF:
            return self._enter(ArmState.EMERGENCY_SHUTOFF, "foam_breach")

        if st == ArmState.IDLE_DOCKED and self.snap.state_elapsed_s >= self.rest_cycle_s:
            return self._enter(ArmState.PICK_SPOON, "simmer_interval_elapsed")

        if st == ArmState.PICK_SPOON and task_done:
            self.snap.holding_spoon = True
            return self._enter(ArmState.STIRRING, "spoon_picked")

        if st == ArmState.STIRRING and self.snap.state_elapsed_s >= self.stir_cycle_s:
            return self._enter(ArmState.DOCK_SPOON, "stir_cycle_complete")

        if st == ArmState.DOCK_SPOON and task_done:
            self.snap.holding_spoon = False
            return self._enter(ArmState.IDLE_DOCKED, "spoon_docked")

        if st == ArmState.EMERGENCY_SHUTOFF and task_done:
            self.snap.holding_spoon = False
            return self._enter(ArmState.SAFE_HALT, "burner_shut_off")

        return self.snap.state
