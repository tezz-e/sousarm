"""Tests for wrist-camera FK mount, pinhole projection, and SceneMemory scanner."""

from __future__ import annotations

import numpy as np

from sousarm.backends.local_mujoco import LocalMuJoCoBackend
from sousarm.perception.wrist_scanner import (
    WristScanner,
    project_pixel_to_plane,
    project_world_to_pixel,
)


def test_wrist_cam_mounted_on_so101_gripper() -> None:
    sim = LocalMuJoCoBackend()
    cam_id = sim.model.camera("wrist_cam").id
    assert cam_id >= 0
    pos_a = sim.data.cam_xpos[cam_id].copy()
    sim.reset(home_deg={"shoulder_pan": 35.0, "shoulder_lift": -20.0, "elbow_flex": 30.0})
    pos_b = sim.data.cam_xpos[cam_id].copy()
    # Camera must move rigidly with the SO-101 arm
    assert float(np.linalg.norm(pos_b - pos_a)) > 0.05


def test_projection_round_trip_on_countertop() -> None:
    cam_pos = np.array([0.05, 0.095, 0.32])
    # Identity camera mat looks straight down (-Z)
    cam_mat = np.eye(3)
    target = np.array([0.12, 0.04, 0.04])
    proj = project_world_to_pixel(target, cam_pos, cam_mat, width=320, height=240, fovy_deg=58.0)
    assert proj is not None
    u, v, depth = proj
    assert abs(depth - 0.28) < 1e-6
    hit = project_pixel_to_plane(u, v, cam_pos, cam_mat, plane_z=0.04, width=320, height=240, fovy_deg=58.0)
    assert hit is not None
    assert np.allclose(hit, target, atol=1e-4)


def test_wrist_scanner_populates_scene_memory() -> None:
    import cv2

    cam_pos = np.array([0.24, 0.095, 0.45])
    cam_mat = np.eye(3)
    frame = np.full((240, 320, 3), (220, 220, 215), dtype=np.uint8)
    # Paint a blue milk carton blob at its projected pixel location
    milk_world = np.array([0.42, 0.24, 0.14])
    u, v, _ = project_world_to_pixel(milk_world, cam_pos, cam_mat, 320, 240, 58.0)
    cv2.rectangle(frame, (int(u) - 18, int(v) - 18), (int(u) + 18, int(v) + 18), (220, 90, 20), -1)

    scanner = WristScanner(fovy_deg=58.0)
    hits = scanner.scan_frame(frame, cam_pos, cam_mat, pose_name="sweep_left")
    assert any(h.label == "milk_carton" for h in hits)
    mem_xyz = scanner.memory.get_xyz("milk_carton")
    assert mem_xyz is not None
    assert np.linalg.norm(np.array(mem_xyz[:2]) - milk_world[:2]) < 0.01


def test_parse_vlm_json_detections() -> None:
    from sousarm.perception.wrist_scanner import _parse_json_detections

    raw = 'Sure! ```json\n[{"label": "stove knob", "box_2d": [400, 300, 600, 500], "confidence": 0.92}]\n```'
    boxes = _parse_json_detections(raw, width=320, height=240)
    assert len(boxes) == 1
    assert boxes[0].label == "stove_knob"
    assert abs(boxes[0].cx_px - 128.0) < 1e-3
    assert abs(boxes[0].cy_px - 120.0) < 1e-3
    assert boxes[0].plane_z_m == 0.040


def test_pot_watch_pose_sees_top_of_pot() -> None:
    from sousarm.control.ik_solver import SO101IKSolver
    from sousarm.perception.wrist_scanner import compute_pot_watch_pose, pot_center_in_view

    vantage = compute_pot_watch_pose(pot_xy=(0.240, 0.095), pot_rim_z=0.165, height_above_rim_m=0.12, standoff_x_m=0.16)
    # Must look down steeply enough (> 30 deg) so the rim doesn't hide the milk inside
    assert 30.0 <= vantage.elevation_deg <= 75.0

    ik = SO101IKSolver()
    res = ik.solve(
        vantage.cam_target_xyz,
        vantage.view_dir_xyz,
        damping=0.015,
        axis_weight=0.10,
        pos_tol=0.015,
        axis_tol=0.35,
    )
    assert res.pos_error_m < 0.02

    sim = LocalMuJoCoBackend()
    sim.reset(home_deg=res.joints_deg)
    cam_pos, cam_mat = sim.get_wrist_camera_pose()
    assert pot_center_in_view(vantage.pot_rim_xyz, cam_pos, cam_mat, width=320, height=240, fovy_deg=58.0)


def test_wrist_scanner_flip_180_and_z_offset() -> None:
    import cv2

    z_off = 0.040
    cam_pos = np.array([0.24, 0.095, 0.45 + z_off])
    cam_mat = np.eye(3)
    frame = np.full((240, 320, 3), (220, 220, 215), dtype=np.uint8)
    milk_world = np.array([0.42, 0.24, 0.14 + z_off])
    u, v, _ = project_world_to_pixel(milk_world, cam_pos, cam_mat, 320, 240, 58.0)
    # Paint blob at unrotated location; flip_180 should rotate before detecting and un-rotate back
    cv2.rectangle(frame, (int(u) - 18, int(v) - 18), (int(u) + 18, int(v) + 18), (220, 90, 20), -1)

    scanner = WristScanner(fovy_deg=58.0, flip_180=True, plane_z_offset=z_off)
    hits = scanner.scan_frame(frame, cam_pos, cam_mat, pose_name="sweep_flip")
    assert any(h.label == "milk_carton" for h in hits)
    mem_xyz = scanner.memory.get_xyz("milk_carton")
    assert mem_xyz is not None
    assert np.allclose(mem_xyz, milk_world, atol=0.015)


def test_local_mujoco_stove_z_offset() -> None:
    sim_0 = LocalMuJoCoBackend(stove_z_offset=0.0)
    sim_cw = LocalMuJoCoBackend(stove_z_offset=0.040)
    assert abs((sim_cw.knob_pos[2] - sim_0.knob_pos[2]) - 0.040) < 1e-6
    assert abs(sim_cw.knob_pos[2] - 0.080) < 0.005


def test_hybrid_detector_prefers_primary_and_falls_back_per_label() -> None:
    from sousarm.perception.wrist_scanner import DetectedBox, HybridDetector

    class _StubDetector:
        def __init__(self, boxes: list[DetectedBox]) -> None:
            self._boxes = boxes

        def detect(self, frame_bgr: np.ndarray) -> list[DetectedBox]:
            return list(self._boxes)

    primary = _StubDetector([DetectedBox("cooking_pot", 100.0, 80.0, 0.90, 0.140)])
    fallback = _StubDetector([
        DetectedBox("cooking_pot", 10.0, 10.0, 0.40, 0.140),
        DetectedBox("milk_carton", 200.0, 90.0, 0.60, 0.140),
    ])
    det = HybridDetector(primary=primary, fallback=fallback, enable_fallback=True)
    boxes = det.detect(np.zeros((120, 240, 3), dtype=np.uint8))
    by_label = {b.label: b for b in boxes}
    assert by_label["cooking_pot"].cx_px == 100.0  # primary wins
    assert by_label["milk_carton"].cx_px == 200.0  # fallback fills missing label
    assert det.last_sources == {"cooking_pot": "primary", "milk_carton": "fallback"}

    det_strict = HybridDetector(primary=primary, fallback=fallback, enable_fallback=False)
    strict_boxes = det_strict.detect(np.zeros((120, 240, 3), dtype=np.uint8))
    assert [b.label for b in strict_boxes] == ["cooking_pot"]


def test_select_primary_pot_prefers_full_central_pot_over_edge_clutter() -> None:
    from sousarm.perception.wrist_scanner import DetectedBox, select_primary_pot

    edge_tray = DetectedBox("cooking_pot", 910.0, 400.0, 0.38, 0.140, xyxy=(864, 296, 960, 593))
    milk_pot = DetectedBox("boiling_milk_pot", 516.0, 345.0, 0.21, 0.140, xyxy=(304, 153, 728, 538))
    picked = select_primary_pot([edge_tray, milk_pot], (720, 960, 3))
    assert picked is milk_pot
