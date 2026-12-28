"""Unit tests for SousArm101 upright-spoon pickup and orbital stirring geometry."""

from __future__ import annotations

import math

import mujoco
import numpy as np

from sousarm.control.stir_controller import (
    DEFAULT_HOLDER_XY,
    DEFAULT_POT_XY,
    build_stir_orbit_waypoints,
    check_spoon_tip_in_pot,
    compute_pot_stir_waypoint,
    compute_spoon_stand_poses,
)


def test_stand_poses_approach_horizontally_with_wroll_90() -> None:
    poses = compute_spoon_stand_poses((0.020, -0.085, 0.218))
    assert poses["pre_grasp"].wrist_roll_deg == 90.0
    assert poses["grasp"].wrist_roll_deg == 90.0
    assert poses["pre_grasp"].approach_axis[2] == 0.0
    dist_pre = math.dist(poses["pre_grasp"].gripper_xyz, poses["grasp"].gripper_xyz)
    assert abs(dist_pre - 0.055) < 1e-6
    assert poses["lift"].gripper_xyz[2] > poses["grasp"].gripper_xyz[2] + 0.10


def test_full_stir_orbit_keeps_positive_rim_clearance() -> None:
    orbit = build_stir_orbit_waypoints(n_per_loop=16, orbit_r_m=0.022, tip_z_m=0.172, tilt_deg=38.0)
    assert len(orbit) == 16
    for wp in orbit:
        assert wp.wrist_roll_deg == 90.0
        assert wp.rim_clearance_m is not None and wp.rim_clearance_m > 0.010
        assert wp.expected_tip_xyz is not None
        assert check_spoon_tip_in_pot(np.array(wp.expected_tip_xyz))


def test_check_spoon_tip_in_pot_rejects_outside() -> None:
    assert check_spoon_tip_in_pot(np.array([DEFAULT_POT_XY[0], DEFAULT_POT_XY[1], 0.165]))
    assert not check_spoon_tip_in_pot(np.array([DEFAULT_HOLDER_XY[0], DEFAULT_HOLDER_XY[1], 0.165]))
    assert not check_spoon_tip_in_pot(np.array([DEFAULT_POT_XY[0], DEFAULT_POT_XY[1], 0.260]))


def test_stir_scene_freejoint_spoon_settles_upright_in_holder() -> None:
    model = mujoco.MjModel.from_xml_path("assets/kitchen_station/mjcf/sousarm_stir_scene.xml")
    data = mujoco.MjData(model)
    data.qpos[:6] = np.radians([20.0, -55.0, 50.0, 15.0, 90.0, 68.0])
    data.ctrl[:6] = data.qpos[:6]
    for _ in range(500):
        mujoco.mj_step(model, data)
    tip_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "spoon_tip_site")
    col_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "spoon_collar_site")
    tip = data.site_xpos[tip_sid]
    col = data.site_xpos[col_sid]
    assert math.hypot(tip[0] - DEFAULT_HOLDER_XY[0], tip[1] - DEFAULT_HOLDER_XY[1]) < 0.025
    assert col[2] > tip[2] + 0.130


def test_spoon_detector_localizes_collar_within_10mm() -> None:
    import cv2
    from sousarm.perception.spoon_detector import detect_spoon_2d_hsv, estimate_collar_world_xyz

    model = mujoco.MjModel.from_xml_path("assets/kitchen_station/mjcf/sousarm_stir_scene.xml")
    data = mujoco.MjData(model)
    data.qpos[:6] = np.radians([20.0, -55.0, 50.0, 15.0, 90.0, 68.0])
    data.ctrl[:6] = data.qpos[:6]
    for _ in range(800):
        mujoco.mj_step(model, data)
    gt = tuple(float(v) for v in data.site_xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "spoon_collar_site")])
    r = mujoco.Renderer(model, height=480, width=640)
    opt = mujoco.MjvOption()
    opt.geomgroup[2] = 1
    opt.geomgroup[3] = 0
    r.update_scene(data, camera="external_cam", scene_option=opt)
    bgr = cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR)
    det = detect_spoon_2d_hsv(bgr)
    assert det is not None
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "external_cam")
    est = estimate_collar_world_xyz(
        det,
        data.cam_xpos[cam_id].copy(),
        data.cam_xmat[cam_id].reshape(3, 3).copy(),
        640, 480, float(model.cam_fovy[cam_id]),
        collar_plane_z=gt[2],
    )
    assert est is not None
    assert math.dist(est, gt) < 0.012

