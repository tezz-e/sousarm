"""Unit tests for SafetyGate clamping, speed ramping, and Z-clearance."""

from sousarm.config import SafetyConfig, WorkspaceConfig
from sousarm.control.safety_gate import SafetyGate


def test_clamps_to_live_so101_limits():
    gate = SafetyGate(SafetyConfig(), WorkspaceConfig())
    res = gate.clamp_and_ramp(
        current_deg={"elbow_flex": 0.0, "wrist_flex": 0.0},
        target_deg={"elbow_flex": 120.0, "wrist_flex": -120.0},
        dt=10.0,
    )
    assert res.was_clamped
    assert res.joints_deg["elbow_flex"] == 90.0  # Live catalog upper limit is 90 deg
    assert res.joints_deg["wrist_flex"] == -95.0  # Live catalog lower limit is -95 deg


def test_rate_limits_transit_and_knob_modes():
    gate = SafetyGate(SafetyConfig(), WorkspaceConfig())
    transit = gate.clamp_and_ramp({"wrist_roll": 0.0}, {"wrist_roll": 90.0}, dt=0.1, knob_mode=False)
    knob = gate.clamp_and_ramp({"wrist_roll": 0.0}, {"wrist_roll": 90.0}, dt=0.1, knob_mode=True)
    assert transit.was_rate_limited
    assert abs(transit.joints_deg["wrist_roll"] - 9.0) < 1e-6  # 90 deg/s * 0.1 s
    assert knob.was_rate_limited
    assert abs(knob.joints_deg["wrist_roll"] - 3.0) < 1e-6  # 30 deg/s * 0.1 s


def test_forbids_lateral_move_inside_pot_below_clearance():
    gate = SafetyGate(SafetyConfig(), WorkspaceConfig())
    # Moving from pot center to spoon rest while still inside pot (z=0.11) -> blocked!
    assert not gate.check_lateral_move_allowed((0.240, 0.095, 0.11), (0.190, -0.275, 0.11))
    # Same lateral move above Z-clearance (0.215) -> allowed!
    assert gate.check_lateral_move_allowed((0.240, 0.095, 0.220), (0.190, -0.275, 0.220))
