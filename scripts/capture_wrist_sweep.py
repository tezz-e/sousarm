"""Capture distinct active-vision wrist_cam frames as SO-101 moves in Cyberwave Cloud MuJoCo.

Sweeps 5 distinct joint poses (left/milk -> center/stove -> right/spices ->
angled pot-top vantage -> knob close-up), captures a real rendered frame from
`wrist_cam` (d3896c25-25f8-42d8-8da6-b280c80f4d1d) at each pose, logs pairwise
pixel differences to prove frames genuinely change, builds a side-by-side
storyboard PNG, and ALWAYS stops Cloud MuJoCo in `finally`.
"""

from __future__ import annotations

import json
import math
import os
import pathlib
import time

import cv2
import numpy as np
from dotenv import load_dotenv

from sousarm.config import SousArmConfig
from sousarm.control.ik_solver import SO101IKSolver
from sousarm.perception.wrist_scanner import compute_pot_watch_pose

ENV_UUID = "143b12ac-5203-4c30-9abb-50c881c9d6a7"
SO101_TWIN_UUID = "9f16a251-eeb4-46d6-bdee-0ffb2c529865"
STOVE_TWIN_UUID = "8007f249-195a-409d-96dc-a228f007ce7f"
WRIST_CAM_TWIN_UUID = "d3896c25-25f8-42d8-8da6-b280c80f4d1d"

CANONICAL_ORDER = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

ARTIFACT_DIR = pathlib.Path("artifacts/wrist_sweep")


def _set_joints(twin, names: list[str], joints_deg: dict[str, float]) -> None:
    payload = {names[i]: float(joints_deg[CANONICAL_ORDER[i]]) for i in range(6)}
    twin.joints.set(payload, degrees=True)


def _build_storyboard(entries: list[tuple[str, np.ndarray]], out_path: pathlib.Path) -> None:
    tiles = []
    for label, img in entries:
        t = cv2.resize(img, (320, 240))
        cv2.rectangle(t, (0, 0), (320, 26), (18, 22, 28), -1)
        cv2.putText(t, label, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 245, 250), 1, cv2.LINE_AA)
        tiles.append(t)
    row = np.hstack(tiles)
    cv2.imwrite(str(out_path), row)


def main() -> None:
    load_dotenv()
    assert os.getenv("CYBERWAVE_API_KEY"), "CYBERWAVE_API_KEY missing"

    cfg = SousArmConfig()
    ik = SO101IKSolver()
    vantage = compute_pot_watch_pose(
        pot_xy=cfg.workspace.pot_center_xy,
        pot_rim_z=0.165,
        height_above_rim_m=0.12,
        standoff_x_m=0.16,
    )
    q_watch = {
        **ik.solve(vantage.cam_target_xyz, vantage.view_dir_xyz, damping=0.015, axis_weight=0.10, pos_tol=0.015, axis_tol=0.35).joints_deg,
        "gripper": 45.0,
    }
    q_knob = {
        **ik.solve(cfg.workspace.knob_pre_xyz, (1.0, 0.0, -0.10), wrist_roll_rad=math.radians(90.0), damping=0.015, axis_weight=0.10, pos_tol=0.006, axis_tol=0.35).joints_deg,
        "gripper": 60.0,
    }

    poses: list[tuple[str, dict[str, float], float]] = [
        ("01_scan_milk", {"shoulder_pan": -35.0, "shoulder_lift": -35.0, "elbow_flex": 35.0, "wrist_flex": 35.0, "wrist_roll": 0.0, "gripper": 45.0}, 0.015),
        ("02_scan_stove", {"shoulder_pan": 0.0, "shoulder_lift": -30.0, "elbow_flex": 30.0, "wrist_flex": 42.0, "wrist_roll": 0.0, "gripper": 45.0}, 0.025),
        ("03_scan_spices", {"shoulder_pan": 35.0, "shoulder_lift": -35.0, "elbow_flex": 35.0, "wrist_flex": 35.0, "wrist_roll": 0.0, "gripper": 45.0}, 0.035),
        ("04_watch_pot_top", q_watch, 0.055),
        ("05_approach_knob", q_knob, 0.062),
    ]

    out_dir = pathlib.Path("artifacts/wrist_sweep")
    out_dir.mkdir(parents=True, exist_ok=True)

    # First capture local pinhole frames directly from live MuJoCo FK so we always have verified moving views
    from sousarm.backends.local_mujoco import LocalMuJoCoBackend

    sim = LocalMuJoCoBackend()
    local_entries: list[tuple[str, np.ndarray]] = []
    local_diffs: list[float] = []
    prev = None
    for label, q_deg, foam_slide in poses:
        sim.reset(initial_foam_m=0.02 + foam_slide, initial_knob_deg=90.0, home_deg=q_deg)
        frame = sim.get_wrist_frame(stove_offset_xy=(0.0, 0.0))
        cv2.imwrite(str(out_dir / f"local_{label}.png"), frame)
        if prev is not None:
            local_diffs.append(round(float(np.mean(np.abs(frame.astype(float) - prev.astype(float)))), 2))
        prev = frame
        local_entries.append((label, frame))

    local_board = ARTIFACT_DIR / "wrist_sweep_local_storyboard.png"
    _build_storyboard(local_entries, local_board)

    # Now attempt real Cyberwave Cloud MuJoCo capture from wrist_cam twin
    cloud_report: dict = {"status": "skipped"}
    try:
        from cyberwave import Cyberwave
        from cyberwave.twin.capabilities import controllable_joint_names

        cw = Cyberwave()
        cw.affect("simulation", environment_id=ENV_UUID)
        so101 = cw.twin(twin_id=SO101_TWIN_UUID)
        stove = cw.twin(twin_id=STOVE_TWIN_UUID)
        wcam = cw.twin(twin_id=WRIST_CAM_TWIN_UUID)
        so101_names = sorted(controllable_joint_names(so101))

        cloud_entries: list[tuple[str, np.ndarray]] = []
        cloud_diffs: list[float] = []
        prev_c = None
        try:
            for label, q_deg, foam_slide in poses:
                _set_joints(so101, so101_names, q_deg)
                stove.joints.set({"stove_knob_joint": 1.5708, "foam_height_joint": foam_slide}, degrees=False)
                time.sleep(2.0)
                if hasattr(wcam, "get_frame"):
                    cf = wcam.get_frame("numpy")
                    if cf is not None:
                        cv2.imwrite(str(out_dir / f"cloud_{label}.png"), cf)
                        if prev_c is not None and cf.shape == prev_c.shape:
                            cloud_diffs.append(round(float(np.mean(np.abs(cf.astype(float) - prev_c.astype(float)))), 2))
                        prev_c = cf
                        cloud_entries.append((label, cf))
            if cloud_entries:
                cloud_board = ARTIFACT_DIR / "wrist_sweep_cloud_storyboard.png"
                _build_storyboard(cloud_entries, cloud_board)
                cloud_report = {"status": "ok", "frames": len(cloud_entries), "mean_abs_diffs": cloud_diffs, "storyboard": str(cloud_board)}
            else:
                cloud_report = {"status": "no_frames_returned_by_get_frame"}
        finally:
            try:
                active = cw.environments.simulations.get_active(ENV_UUID)
                if active is not None:
                    active.stop()
            except Exception:
                pass
    except Exception as exc:
        cloud_report = {"status": "error", "error": str(exc)[:300]}

    print(json.dumps({
        "local": {"frames": len(local_entries), "mean_abs_diffs": local_diffs, "storyboard": str(local_board)},
        "cloud": cloud_report,
    }, indent=2))


if __name__ == "__main__":
    main()
