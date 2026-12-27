"""Unit tests verifying DLS IK convergence across all SousArm101 world waypoints."""

import math

import numpy as np

from sousarm.control.ik_solver import SO101IKSolver


def test_all_sousarm_waypoints_converge():
    ik = SO101IKSolver()
    waypoints = [
        ("knob_pre",     (0.068,  0.095, 0.055), (1.0,  0.0, -0.10)),
        ("knob_grip",    (0.118,  0.095, 0.040), (1.0,  0.0,  0.00)),
        ("knob_retreat", (0.075,  0.095, 0.070), (1.0,  0.0, -0.10)),
        ("pot_above",    (0.145,  0.095, 0.220), (0.80, 0.0, -0.60)),
        ("pot_stir",     (0.155,  0.095, 0.185), (0.80, 0.0, -0.60)),
        ("pot_orbit_r",  (0.170,  0.125, 0.185), (0.80, 0.0, -0.60)),
        ("pot_orbit_l",  (0.170,  0.065, 0.185), (0.80, 0.0, -0.60)),
        ("spoon_above",  (0.045, -0.130, 0.160), (0.55, -0.35, -0.76)),
        ("spoon_dock",   (0.045, -0.130, 0.065), (0.55, -0.35, -0.76)),
    ]
    for name, pos, axis in waypoints:
        res = ik.solve(
            pos,
            axis,
            wrist_roll_rad=0.0,
            damping=0.015,
            pos_weight=1.0,
            axis_weight=0.10,
            pos_tol=0.004,
            axis_tol=0.35,
            max_iters=350,
            restarts=6,
        )
        assert res.converged, f"{name} failed: pos_err={res.pos_error_m*1000:.1f}mm, ax_err={math.degrees(res.axis_error_rad):.1f}deg"
        assert res.pos_error_m <= 0.004


def test_knob_wrist_roll_twist_stays_locked():
    ik = SO101IKSolver()
    r90 = ik.solve((0.118, 0.095, 0.040), (1.0, 0.0, 0.0), wrist_roll_rad=math.pi / 2, damping=0.015, axis_weight=0.10, pos_tol=0.004, axis_tol=0.35)
    r0 = ik.solve((0.118, 0.095, 0.040), (1.0, 0.0, 0.0), wrist_roll_rad=0.0, damping=0.015, axis_weight=0.10, pos_tol=0.004, axis_tol=0.35)
    assert r90.converged and r0.converged
    p90, _ = ik.forward_kinematics(r90.joints_rad)
    p0, _ = ik.forward_kinematics(r0.joints_rad)
    drift_m = float(np.linalg.norm(p90 - p0))
    assert drift_m < 0.003, f"Knob wrist-roll drifted {drift_m*1000:.2f} mm!"
    assert abs(r90.joints_deg["wrist_roll"] - 90.0) < 0.1
    assert abs(r0.joints_deg["wrist_roll"] - 0.0) < 0.1
