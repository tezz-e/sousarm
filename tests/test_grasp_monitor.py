"""Tests for STS3215-style gripper current / stall-torque grasp feedback."""

from __future__ import annotations

from sousarm.backends.local_mujoco import LocalMuJoCoBackend
from sousarm.control.grasp_monitor import GraspContactDetector
from sousarm.control.ik_solver import SO101IKSolver
from sousarm.control.safety_gate import SafetyGate


def test_empty_air_close_does_not_confirm_grasp() -> None:
    sim = LocalMuJoCoBackend(stove_z_offset=0.040)
    gate = SafetyGate(sim.cfg.safety, sim.cfg.workspace)
    det = GraspContactDetector()
    home = {"shoulder_pan": 0.0, "shoulder_lift": -30.0, "elbow_flex": 30.0, "wrist_flex": 42.0, "wrist_roll": 0.0, "gripper": 62.0}
    sim.reset(initial_knob_deg=90.0, home_deg=home)

    confirmed = False
    for _ in range(12):
        cur = sim.get_joints_deg()
        cmd = gate.clamp_and_ramp(cur, {**home, "gripper": -8.0}, dt=0.1, knob_mode=False)
        sim.set_joints_deg(cmd.joints_deg)
        sim.step_physics(dt=0.1)
        t, qa, qc = sim.get_gripper_telemetry()
        reading = det.update(t, qa, qc)
        confirmed = confirmed or reading.grasp_confirmed

    assert not confirmed
    assert reading.est_current_ma < 100.0
    assert reading.stall_err_deg < 1.0


def test_knob_fin_clamp_confirms_physical_grasp() -> None:
    sim = LocalMuJoCoBackend(stove_z_offset=0.040)
    gate = SafetyGate(sim.cfg.safety, sim.cfg.workspace)
    ik = SO101IKSolver()
    det = GraspContactDetector()

    # Aligned with horizontal fin at knob=90 deg (wrist_roll=0 deg, x=0.130 fin center)
    r_ik = ik.solve(
        (0.130, 0.095, 0.080),
        (1.0, 0.0, 0.0),
        wrist_roll_rad=0.0,
        damping=0.015,
        axis_weight=0.12,
        pos_tol=0.006,
        axis_tol=0.30,
        max_iters=300,
        restarts=6,
    )
    home = {**r_ik.joints_deg, "gripper": 62.0}
    sim.reset(initial_knob_deg=90.0, home_deg=home)

    confirmed = False
    peak_ma = 0.0
    for _ in range(12):
        cur = sim.get_joints_deg()
        cmd = gate.clamp_and_ramp(cur, {**home, "gripper": -8.0}, dt=0.1, knob_mode=False)
        sim.set_joints_deg(cmd.joints_deg)
        sim.step_physics(dt=0.1)
        t, qa, qc = sim.get_gripper_telemetry()
        reading = det.update(t, qa, qc)
        confirmed = confirmed or reading.grasp_confirmed
        peak_ma = max(peak_ma, reading.est_current_ma)

    assert confirmed
    assert peak_ma > 400.0
    assert reading.stall_err_deg > 3.0
