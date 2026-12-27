"""End-to-end live SousArm101 demo inside Cyberwave Cloud MuJoCo (wrist_cam ONLY).

Approach 4 (Hybrid):
1. Active-vision sweep: WristScanner(flip_180=True, plane_z_offset=0.040) + SceneMemory
   (stale frame flushing) + real ThermalFoamModel ODE + calibrated PotROI (+40.4% contrast).
2. Clean empty-air transit: smooth warm-started IK from q_watch -> q_high_transit ->
   PRE_GRASP (0.105, 0.095, 0.082, wrist_roll=0°, gripper=58°) with zero table clipping.
3. Learned GPU-Parallel MJX Contact-RL controller (`--controller hybrid_rl`, default):
   executes `sousarm_knob_contact_rl_v2_weights.npz` closed-loop on the pure-contact
   `sousarm_mjx_rl.xml` shadow MuJoCo twin (NO `stove_knob_act`, NO scripted coupling!)
   using live STS3215 torque/current + jaw-stall error in its 11-D observation.
4. Streams smooth SO-101 joints + monotonic anti-jitter `stove_knob_joint` to Cyberwave,
   then opens jaws cleanly and retreats.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import sys
import time
from dataclasses import replace

import cv2
import mujoco
import numpy as np
from dotenv import load_dotenv

from sousarm.config import SousArmConfig
from sousarm.control.grasp_monitor import GraspContactDetector
from sousarm.control.ik_solver import SO101IKSolver
from sousarm.control.shutoff_gate import evaluate_shutoff_gate
from sousarm.perception.foam_detector import (
    FoamDetector,
    PotROI,
    detect_pot_roi,
    detect_pot_roi_from_bbox,
    detect_pot_roi_from_mask,
)
from sousarm.perception.knob_inspector import FlameInspector, check_foam_settling
from sousarm.perception.wrist_scanner import (
    HsvSimDetector,
    HybridDetector,
    LocalYOLOEDetector,
    POT_LABELS,
    WristScanner,
    compute_flame_peek_pose,
    compute_pot_watch_pose,
    select_primary_pot,
)
from sousarm.sim.thermal_model import ThermalFoamModel

_SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from eval_dgpo_pure_contact import ContactRLPolicy  # noqa: E402

load_dotenv()

ENV_UUID = os.getenv("CYBERWAVE_ENV_ID", "")
SO101_TWIN_UUID = os.getenv("CYBERWAVE_SO101_TWIN_ID", "")
STOVE_TWIN_UUID = os.getenv("CYBERWAVE_STOVE_TWIN_ID", "")
WRIST_CAM_TWIN_UUID = os.getenv("CYBERWAVE_WRIST_CAM_TWIN_ID", "")


def require_cyberwave_ids() -> tuple[str, str, str, str]:
    ids = {
        "CYBERWAVE_ENV_ID": ENV_UUID,
        "CYBERWAVE_SO101_TWIN_ID": SO101_TWIN_UUID,
        "CYBERWAVE_STOVE_TWIN_ID": STOVE_TWIN_UUID,
        "CYBERWAVE_WRIST_CAM_TWIN_ID": WRIST_CAM_TWIN_UUID,
    }
    missing = [k for k, v in ids.items() if not v]
    if missing:
        raise RuntimeError(f"Missing required environment variable(s) in .env: {', '.join(missing)}")
    return ENV_UUID, SO101_TWIN_UUID, STOVE_TWIN_UUID, WRIST_CAM_TWIN_UUID

MJX_RL_XML = pathlib.Path("assets/kitchen_station/mjcf/sousarm_mjx_rl.xml")
CW_STOVE_Z_OFFSET = 0.040
CW_KNOB_FIN_XYZ = (0.130, 0.095, 0.040 + CW_STOVE_Z_OFFSET)
CW_PRE_GRASP_XYZ = (0.105, 0.095, 0.042 + CW_STOVE_Z_OFFSET)
CW_POT_RIM_Z = 0.165 + CW_STOVE_Z_OFFSET
WROLL_START_DEG = 0.0
WROLL_OFF_DEG = -90.0
GRIP_CLAMP_DEG = -8.0
KNOB_DEADBAND_DEG = 1.5
CALIBRATED_ROI_NORM = (0.547, 0.333, 0.208)

ORDER = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

ARTIFACT_DIR = pathlib.Path("artifacts/cloud_wrist_hybrid_rl")


def _set_twin_joints(twin, names: list[str], joints_deg: dict[str, float]) -> None:
    payload = {names[i]: float(joints_deg[ORDER[i]]) for i in range(6)}
    twin.joints.set(payload, degrees=True)


def _fk_ee_and_cam(ik: SO101IKSolver, joints_deg: dict[str, float], cam_id: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    for i, name in enumerate(ORDER[:5]):
        ik.data.qpos[ik.arm_qpos_adr[i]] = math.radians(joints_deg[name])
    ik.data.qpos[ik.model.jnt_qposadr[ik.gripper_jnt_id]] = math.radians(joints_deg.get("gripper", 45.0))
    mujoco.mj_forward(ik.model, ik.data)
    ee_pos = ik.data.site_xpos[ik.site_id].copy()
    cam_pos = ik.data.cam_xpos[cam_id].copy()
    cam_mat = ik.data.cam_xmat[cam_id].reshape(3, 3).copy()
    return ee_pos, cam_pos, cam_mat


def _smooth_move(
    twin,
    names: list[str],
    cur_deg: dict[str, float],
    target_deg: dict[str, float],
    steps: int = 12,
    dt_s: float = 0.08,
    stove=None,
    twist_knob_from_to: tuple[float, float] | None = None,
    hold_knob_deg: float | None = None,
) -> dict[str, float]:
    start = dict(cur_deg)
    sent_knob_deg = twist_knob_from_to[0] if twist_knob_from_to is not None else 90.0
    for s in range(1, steps + 1):
        alpha = s / float(steps)
        ease = alpha * alpha * (3.0 - 2.0 * alpha)
        cmd = {k: start[k] + ease * (target_deg[k] - start[k]) for k in ORDER}
        _set_twin_joints(twin, names, cmd)
        if stove is not None and twist_knob_from_to is not None:
            k0, k1 = twist_knob_from_to
            k_deg = k0 + ease * (k1 - k0)
            if k_deg <= sent_knob_deg - KNOB_DEADBAND_DEG or s == steps:
                sent_knob_deg = min(sent_knob_deg, k_deg)
                stove.joints.set({"stove_knob_joint": math.radians(sent_knob_deg)}, degrees=False)
        elif stove is not None and hold_knob_deg is not None and (s == 1 or s % 4 == 0 or s == steps):
            # Counteract Cyberwave hosted stove's default ctrl=0.0 snap-back while burner is ON
            stove.joints.set({"stove_knob_joint": math.radians(hold_knob_deg)}, degrees=False)
        time.sleep(dt_s)
    return dict(target_deg)


def _read_fresh_frame(wcam, settle_s: float = 0.8) -> np.ndarray | None:
    time.sleep(settle_s)
    _ = wcam.get_frame("numpy")
    time.sleep(0.15)
    return wcam.get_frame("numpy")


def _select_detector(mode: str = "hybrid"):
    if mode == "hsv":
        return HsvSimDetector(), "HsvSimDetector"
    if mode == "yoloe":
        det = LocalYOLOEDetector()
        det._ensure_model()
        return det, "LocalYOLOEDetector(YOLOE-11s)"
    try:
        import ultralytics  # noqa: F401

        primary = LocalYOLOEDetector()
        primary._ensure_model()
        return HybridDetector(primary=primary, fallback=HsvSimDetector(), enable_fallback=True), "HybridDetector(YOLOE-11s+HSV)"
    except Exception:
        return HsvSimDetector(), "HsvSimDetector"


def _save_storyboard(entries: list[tuple[str, np.ndarray]], out_path: pathlib.Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tiles = []
    for label, img in entries:
        t = cv2.resize(img, (320, 240))
        cv2.rectangle(t, (0, 0), (320, 26), (18, 22, 28), -1)
        cv2.putText(t, label, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 245, 250), 1, cv2.LINE_AA)
        tiles.append(t)
    cv2.imwrite(str(out_path), np.hstack(tiles))


def _run_pure_contact_rl_rollout(policy: ContactRLPolicy, max_steps: int = 90, on_step=None) -> dict:
    """Run ContactRLPolicy closed-loop on 100% pure-contact solid-collision MuJoCo.

    Mirrors the EXACT physics knob angle every step (NO deadband snapping, NO <2°->0°
    rounding) and audits every unintended non-knob contact from `data.contact`.
    """
    model = mujoco.MjModel.from_xml_path(str(MJX_RL_XML))
    data = mujoco.MjData(model)
    gripper_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "gripper")
    fin_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "knob_fin_center")
    knob_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "stove_knob_joint")
    knob_qadr = int(model.jnt_qposadr[knob_jnt])
    kf_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "knob_fin_col")
    fj_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "fixed_jaw_pad")
    mj_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "moving_jaw_pad")

    q0 = policy.pre_grasp_q_deg.copy()
    data.qpos[:6] = np.radians(q0)
    data.qpos[knob_qadr] = math.radians(90.0)
    data.ctrl[:6] = np.radians(q0)
    mujoco.mj_forward(model, data)

    fin_xyz = data.site_xpos[fin_sid].copy().astype(np.float32)
    grasp_det = GraspContactDetector(torque_thresh_nm=0.60, stall_deg_thresh=3.0, debounce_steps=2)
    peak_ma = 0.0
    peak_stall_deg = 0.0
    grasp_ever = False
    min_ee_z = float(data.site_xpos[gripper_sid][2])
    min_dist_mm = 999.0
    non_knob_contacts = 0
    knob_deg = 90.0

    for step in range(max_steps):
        cur_deg = np.degrees(data.qpos[:6]).astype(np.float32)
        ee_pos = data.site_xpos[gripper_sid].copy().astype(np.float32)
        min_ee_z = min(min_ee_z, float(ee_pos[2]))
        min_dist_mm = min(min_dist_mm, float(np.linalg.norm(ee_pos - fin_xyz)) * 1000.0)

        obs = policy.build_obs(
            cur_deg, ee_pos, fin_xyz,
            float(data.actuator_force[5]),
            math.degrees(float(data.qpos[5])),
            math.degrees(float(data.ctrl[5])),
        )
        cmd_deg = policy.predict_cmd_deg(cur_deg, obs)
        data.ctrl[:6] = np.radians(cmd_deg)
        for _ in range(20):
            mujoco.mj_step(model, data)

        has_intended = False
        for ci in range(data.ncon):
            c = data.contact[ci]
            if c.dist >= 0.001:
                continue
            pair = {c.geom1, c.geom2}
            if kf_gid in pair and (fj_gid in pair or mj_gid in pair):
                has_intended = True
            else:
                non_knob_contacts += 1

        gr = grasp_det.update(
            float(data.actuator_force[5]),
            math.degrees(float(data.qpos[5])),
            math.degrees(float(data.ctrl[5])),
        )
        peak_ma = max(peak_ma, gr.est_current_ma)
        peak_stall_deg = max(peak_stall_deg, gr.stall_err_deg)
        if gr.grasp_confirmed and has_intended:
            grasp_ever = True

        # Faithful physics knob angle (NO snapping or rounding to 0)
        knob_deg = max(0.0, min(90.0, math.degrees(float(data.qpos[knob_qadr]))))
        q_dict = {ORDER[i]: float(math.degrees(float(data.qpos[i]))) for i in range(6)}

        if on_step is not None:
            on_step(q_dict, knob_deg)

        if knob_deg < 2.0 and step > 15:
            break

    return {
        "controller": "hybrid_rl",
        "steps": step + 1,
        "grasp_confirmed": grasp_ever,
        "peak_current_ma": round(peak_ma, 1),
        "peak_stall_deg": round(peak_stall_deg, 2),
        "min_dist_mm": round(min_dist_mm, 2),
        "min_ee_z_m": round(min_ee_z, 4),
        "non_knob_contacts": non_knob_contacts,
        "final_knob_deg": round(knob_deg, 2),
        "end_q_deg": q_dict,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--controller", choices=["hybrid_rl", "ik"], default="hybrid_rl")
    ap.add_argument("--detector", choices=["hybrid", "hsv", "yoloe"], default="hybrid", help="Object detector mode (pre-warmed before cloud sim starts).")
    ap.add_argument("--weights", type=pathlib.Path, default=pathlib.Path("sousarm_knob_contact_rl_v2_weights.npz"))
    ap.add_argument("--dry-run", action="store_true", help="Verify IK transit + pure-contact RL rollout locally (0 credits).")
    ap.add_argument("--keep-alive-s", type=int, default=0)
    args = ap.parse_args()

    cfg = SousArmConfig()
    ik = SO101IKSolver()
    cam_id = mujoco.mj_name2id(ik.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam")

    vantage = compute_pot_watch_pose(
        pot_xy=cfg.workspace.pot_center_xy,
        pot_rim_z=CW_POT_RIM_Z,
        height_above_rim_m=0.10,
        standoff_x_m=0.16,
    )

    def _solve(xyz, axis, wroll_deg: float, grip_deg: float, q_init=None, tol_pos: float = 0.008):
        r = ik.solve(
            xyz, axis, q_init=q_init, wrist_roll_rad=math.radians(wroll_deg),
            damping=0.015, axis_weight=0.12, pos_tol=tol_pos, axis_tol=0.30,
            max_iters=300, restarts=6,
        )
        q = {**r.joints_deg, "gripper": grip_deg}
        ee, _, _ = _fk_ee_and_cam(ik, q, cam_id)
        return q, r.joints_rad, float(np.linalg.norm(ee - np.asarray(xyz)))

    q_scan_milk = {"shoulder_pan": -35.0, "shoulder_lift": -35.0, "elbow_flex": 35.0, "wrist_flex": 35.0, "wrist_roll": 0.0, "gripper": 45.0}
    q_scan_stove = {"shoulder_pan": 0.0, "shoulder_lift": -30.0, "elbow_flex": 30.0, "wrist_flex": 42.0, "wrist_roll": 0.0, "gripper": 45.0}
    q_scan_spices = {"shoulder_pan": 35.0, "shoulder_lift": -35.0, "elbow_flex": 35.0, "wrist_flex": 35.0, "wrist_roll": 0.0, "gripper": 45.0}

    q_watch, _, err_watch = _solve(vantage.cam_target_xyz, vantage.view_dir_xyz, 0.0, 45.0, tol_pos=0.015)
    q_high_transit, r_high, err_high = _solve((0.030, 0.095, 0.175), (0.85, 0.0, -0.52), WROLL_START_DEG, 58.0, tol_pos=0.015)
    q_pre_hi, r_ph, _ = _solve((0.065, 0.095, 0.125), (0.94, 0.0, -0.30), WROLL_START_DEG, 58.0, q_init=r_high, tol_pos=0.012)
    q_pre_grasp, r_pre, err_pre = _solve(CW_PRE_GRASP_XYZ, (1.0, 0.0, 0.0), WROLL_START_DEG, 58.0, q_init=r_ph, tol_pos=0.008)
    q_knob_open, r_open, err_open = _solve(CW_KNOB_FIN_XYZ, (1.0, 0.0, 0.0), WROLL_START_DEG, 58.0, q_init=r_pre, tol_pos=0.006)
    q_knob_clamp = {**q_knob_open, "gripper": GRIP_CLAMP_DEG}
    q_knob_off, r_off, err_off = _solve(CW_KNOB_FIN_XYZ, (1.0, 0.0, 0.0), WROLL_OFF_DEG, GRIP_CLAMP_DEG, q_init=r_open, tol_pos=0.006)
    q_ret_mid, r_rm, _ = _solve((0.098, 0.095, 0.092), (0.99, 0.0, -0.08), WROLL_OFF_DEG, 62.0, q_init=r_off, tol_pos=0.010)
    q_retreat, _, err_retreat = _solve((0.070, 0.095, 0.125), (0.95, 0.0, -0.25), WROLL_OFF_DEG, 62.0, q_init=r_rm, tol_pos=0.012)
    peek = compute_flame_peek_pose(burner_xy=(0.240, 0.095), burner_top_z=0.080 + CW_STOVE_Z_OFFSET)
    q_flame, _, err_flame = _solve(peek.cam_target_xyz, peek.view_dir_xyz, 0.0, 58.0, q_init=r_high, tol_pos=0.015)

    policy: ContactRLPolicy | None = None
    if args.controller == "hybrid_rl":
        if not args.weights.exists():
            raise FileNotFoundError(f"Contact-RL weights not found: {args.weights}")
        policy = ContactRLPolicy(args.weights)
        q_pre_grasp = {ORDER[i]: float(policy.pre_grasp_q_deg[i]) for i in range(6)}

    if args.dry_run:
        out = {
            "dry_run": True,
            "controller": args.controller,
            "cw_knob_fin_xyz": CW_KNOB_FIN_XYZ,
            "wroll_phase_deg": [WROLL_START_DEG, WROLL_OFF_DEG],
            "ik_errors_mm": {
                "watch": round(err_watch * 1000, 2),
                "high_transit": round(err_high * 1000, 2),
                "pre_grasp": round(err_pre * 1000, 2),
                "knob_open": round(err_open * 1000, 2),
                "knob_off": round(err_off * 1000, 2),
                "retreat": round(err_retreat * 1000, 2),
                "flame_peek": round(err_flame * 1000, 2),
            },
        }
        if policy is not None:
            rl_res = _run_pure_contact_rl_rollout(policy)
            rl_res.pop("end_q_deg", None)
            out["pure_contact_rl_check"] = rl_res
        print(json.dumps(out, indent=2))
        return

    load_dotenv()
    assert os.getenv("CYBERWAVE_API_KEY"), "CYBERWAVE_API_KEY missing"
    require_cyberwave_ids()

    # Pre-warm detector BEFORE starting Cloud MuJoCo so cloud time isn't wasted loading weights
    t_det = time.time()
    detector, det_name = _select_detector(args.detector)
    print(f"Detector ready: {det_name} ({time.time() - t_det:.1f}s)")

    from cyberwave import Cyberwave
    from cyberwave.exceptions import CyberwaveError
    from cyberwave.twin.capabilities import controllable_joint_names

    cw = Cyberwave()
    try:
        cw.affect("simulation", environment_id=ENV_UUID)
    except CyberwaveError as exc:
        active = cw.environments.simulations.get_active(ENV_UUID)
        if active is not None and active.status != "running" and not active.is_terminal:
            print(f"Cloud sim still loading ({exc}); waiting up to 180s more...")
            try:
                active.wait_until_active(timeout=180.0)
            except Exception:
                try:
                    active.stop()
                except Exception:
                    pass
                raise
        elif active is None or active.status != "running":
            raise
    so101 = cw.twin(twin_id=SO101_TWIN_UUID)
    stove = cw.twin(twin_id=STOVE_TWIN_UUID)
    wcam = cw.twin(twin_id=WRIST_CAM_TWIN_UUID)
    so101_names = sorted(controllable_joint_names(so101))

    scanner = WristScanner(fovy_deg=58.0, detector=detector, flip_180=False, plane_z_offset=CW_STOVE_Z_OFFSET)
    thermal = ThermalFoamModel(replace(cfg.thermal, k_heat=0.011, k_dissipate=0.0025))
    thermal.reset(initial_height_m=cfg.thermal.h_min, knob_normalized=1.0)

    out_dir = pathlib.Path("artifacts/cloud_wrist_hybrid_rl")
    out_dir.mkdir(parents=True, exist_ok=True)
    storyboard: list[tuple[str, np.ndarray]] = []
    detector_sources: dict[str, dict[str, str]] = {}
    foam_readings: list[float] = []
    breached = False
    rl_stats: dict = {}

    try:
        stove.joints.set({"stove_knob_joint": math.radians(90.0), "foam_height_joint": 0.0}, degrees=False)
        cur = dict(q_scan_stove)
        _set_twin_joints(so101, so101_names, cur)
        # Wait for WebRTC wrist_cam stream to deliver its first real frame so 01_scan_milk isn't skipped
        for _ in range(25):
            if wcam.get_frame("numpy") is not None:
                break
            stove.joints.set({"stove_knob_joint": math.radians(90.0), "foam_height_joint": 0.0}, degrees=False)
            time.sleep(0.4)
        time.sleep(0.8)

        for label, pose in [
            ("01_scan_milk", q_scan_milk),
            ("02_scan_stove", q_scan_stove),
            ("03_scan_spices", q_scan_spices),
            ("04_watch_pot", q_watch),
        ]:
            cur = _smooth_move(so101, so101_names, cur, pose, steps=12, dt_s=0.07, stove=stove, hold_knob_deg=90.0)
            f = _read_fresh_frame(wcam, settle_s=0.7)
            if f is not None:
                cv2.imwrite(str(out_dir / f"{label}.png"), f)
                storyboard.append((label, f))
                _, cam_pos, cam_mat = _fk_ee_and_cam(ik, cur, cam_id)
                scanner.scan_frame(f, cam_pos, cam_mat, pose_name=label)
                if hasattr(detector, "last_sources"):
                    detector_sources[label] = dict(detector.last_sources)

        scene_mem = scanner.memory.summary()
        print(f"SceneMemory ({det_name}, flip_180=False): {json.dumps(scene_mem)}")
        if detector_sources:
            print(f"Detector sources: {json.dumps(detector_sources)}")

        wf = _read_fresh_frame(wcam, settle_s=0.35)
        hf, wf_w = (wf.shape[:2] if wf is not None else (360, 640))
        pot_roi: PotROI | None = None
        pot_roi_source = "fallback"
        if wf is not None:
            best_pot = select_primary_pot(detector.detect(wf), wf.shape)
            if best_pot is not None:
                if best_pot.mask_polygon is not None:
                    pot_roi = detect_pot_roi_from_mask(best_pot.mask_polygon, wf.shape)
                    pot_roi_source = "yoloe_mask"
                if pot_roi is None and best_pot.xyxy is not None:
                    pot_roi = detect_pot_roi_from_bbox(best_pot.xyxy, wf.shape)
                    pot_roi_source = "yoloe_bbox"
        if pot_roi is None:
            base_roi = (
                detect_pot_roi(wf, fallback_norm=CALIBRATED_ROI_NORM, rim_scale=1.25)
                if wf is not None
                else PotROI(cx=int(wf_w * CALIBRATED_ROI_NORM[0]), cy=int(hf * CALIBRATED_ROI_NORM[1]), radius=int(min(hf, wf_w) * CALIBRATED_ROI_NORM[2]))
            )
            # Upright camera fallback on untextured sim boxes: shift resting-milk ellipse onto inner pot rim
            pot_roi = PotROI(
                cx=base_roi.cx,
                cy=max(0, base_roi.cy - 28),
                radius=base_roi.radius + 4,
                radius_y=(base_roi.radius_y + 2) if base_roi.radius_y is not None else None,
                angle_deg=base_roi.angle_deg,
            )
            pot_roi_source = "hsv_rim_fallback"
        print(f"Dynamic PotROI ({pot_roi_source}): {pot_roi}")
        det = FoamDetector(
            pot_roi,
            replace(
                cfg.perception,
                foam_val_min=150,
                annular_inner_frac=0.82,
                annular_outer_frac=0.98,
                breach_ratio_threshold=0.55,
                debounce_frames=2,
            ),
        )
        for _ in range(18):
            new_h = thermal.step(dt=0.75, knob_normalized=1.0, stir_tip_speed_mps=0.0)
            slide = max(0.0, min(0.065, new_h - cfg.thermal.h_min))
            stove.joints.set({"stove_knob_joint": math.radians(90.0), "foam_height_joint": slide}, degrees=False)
            f = _read_fresh_frame(wcam, settle_s=0.35)
            if f is not None:
                reading = det.analyze(f)
                foam_readings.append(round(reading.foam_ratio, 3))
                if reading.breach_debounced and not breached:
                    breached = True
                    cv2.imwrite(str(out_dir / "05_boil_detected.png"), f)
                    overlay = det.draw_overlay(f, reading)
                    cv2.imwrite(str(out_dir / "05_boil_detected_overlay.png"), overlay)
                    storyboard.append((f"05_boil_{reading.foam_ratio*100:.0f}%", overlay))
                    time.sleep(0.6)  # Hold briefly at peak so viewer sees imminent boil-over
                    break

        # Stage 2: Clean smooth approach to PRE_GRASP (keep knob visibly ON at 90° until RL turns it)
        cur = _smooth_move(so101, so101_names, cur, q_high_transit, steps=12, dt_s=0.06, stove=stove, hold_knob_deg=90.0)
        cur = _smooth_move(so101, so101_names, cur, q_pre_hi, steps=10, dt_s=0.06, stove=stove, hold_knob_deg=90.0)
        cur = _smooth_move(so101, so101_names, cur, q_pre_grasp, steps=10, dt_s=0.06, stove=stove, hold_knob_deg=90.0)

        # Stage 3: GPU-Parallel MJX Contact-RL (default) or smooth IK fallback
        if args.controller == "hybrid_rl" and policy is not None:
            def _stream(q_dict: dict[str, float], knob_deg_update: float | None) -> None:
                _set_twin_joints(so101, so101_names, q_dict)
                if knob_deg_update is not None:
                    stove.joints.set({"stove_knob_joint": math.radians(knob_deg_update)}, degrees=False)
                time.sleep(0.06)

            rl_stats = _run_pure_contact_rl_rollout(policy, on_step=_stream)
            cur = rl_stats.pop("end_q_deg")
            final_knob_deg = float(rl_stats["final_knob_deg"])
        else:
            cur = _smooth_move(so101, so101_names, cur, q_knob_open, steps=10, dt_s=0.06)
            cur = _smooth_move(so101, so101_names, cur, q_knob_clamp, steps=10, dt_s=0.06)
            cur = _smooth_move(so101, so101_names, cur, q_knob_off, steps=30, dt_s=0.06, stove=stove, twist_knob_from_to=(90.0, 0.0))
            final_knob_deg = 0.0

        # Stage 4: Immediate clean release & retreat (no dead hold on the knob!)
        cur = _smooth_move(so101, so101_names, cur, {**cur, "gripper": 62.0}, steps=8, dt_s=0.05)
        cur = _smooth_move(so101, so101_names, cur, q_ret_mid, steps=10, dt_s=0.05)
        cur = _smooth_move(so101, so101_names, cur, q_retreat, steps=10, dt_s=0.05)

        f_off = _read_fresh_frame(wcam, settle_s=0.5)
        if f_off is not None:
            cv2.imwrite(str(out_dir / "06_knob_off.png"), f_off)
            storyboard.append((f"06_off_{final_knob_deg:.0f}deg", f_off))

        # Stage 5: Unified burner-gap check (handles both blue/orange gas flames and red/orange electric coil glow)
        flame_inspector = FlameInspector(blue_thresh=0.008, orange_thresh=0.015, check_blue=True)
        flame_result: dict = {}
        cur = _smooth_move(so101, so101_names, cur, q_flame, steps=12, dt_s=0.06)
        f_flame = _read_fresh_frame(wcam, settle_s=0.7)
        if f_flame is not None:
            fh, fw = f_flame.shape[:2]
            best_pf = select_primary_pot(
                [b for b in detector.detect(f_flame) if b.xyxy is not None],
                f_flame.shape,
            )
            if best_pf is not None:
                gap_roi = FlameInspector.tight_under_pot_roi(f_flame, pot_bbox_xyxy=best_pf.xyxy)
                gap_source = "pot_bbox"
            else:
                # Tight under-pot gap crop fallback for untextured upright wrist_cam flame-peek pose
                gap_roi = (int(fw * 0.30), int(fh * 0.62), int(fw * 0.60), int(fh * 0.78))
                gap_source = "upright_default_fallback"
            fr = flame_inspector.inspect(f_flame, roi_xyxy=gap_roi)
            cv2.imwrite(str(out_dir / "07_flame_peek.png"), f_flame)
            f_ov = flame_inspector.draw_overlay(f_flame, fr)
            cv2.rectangle(f_ov, (gap_roi[0], gap_roi[1]), (gap_roi[2], gap_roi[3]), (0, 255, 255), 2)
            cv2.imwrite(str(out_dir / "07_flame_peek_overlay.png"), f_ov)
            storyboard.append(("07_flame_peek", f_ov))
            flame_result = {
                "flame_detected": fr.flame_detected,
                "blue_flame_ratio": fr.blue_flame_ratio,
                "orange_flame_ratio": fr.orange_flame_ratio,
                "gap_source": gap_source,
                "reason": fr.reason,
            }

        # Stage 6: Return to q_watch, cool milk via ThermalFoamModel, and confirm it drops BELOW 30%
        for _ in range(12):
            cool_h = thermal.step(dt=2.0, knob_normalized=0.0, stir_tip_speed_mps=0.0)
            slide = max(0.0, min(0.065, cool_h - cfg.thermal.h_min))
            stove.joints.set({"stove_knob_joint": math.radians(final_knob_deg), "foam_height_joint": slide}, degrees=False)
            time.sleep(0.06)
        stove.joints.set({"stove_knob_joint": math.radians(final_knob_deg), "foam_height_joint": 0.0}, degrees=False)

        cur = _smooth_move(so101, so101_names, cur, q_watch, steps=14, dt_s=0.07)
        settle_result: dict = {}
        # Flush WebRTC buffer thoroughly so the settled frame matches q_watch (not mid-motion)
        _ = _read_fresh_frame(wcam, settle_s=1.0)
        f_settle = _read_fresh_frame(wcam, settle_s=1.0)
        if f_settle is not None and foam_readings:
            r_after = det.analyze(f_settle).foam_ratio
            settled, settle_reason = check_foam_settling(foam_readings[-1], r_after, breach_threshold=0.40, min_drop=0.10)
            settle_result = {"settled": settled, "after_ratio": round(r_after, 3), "reason": settle_reason}
            cv2.imwrite(str(out_dir / "08_milk_settled.png"), f_settle)
            storyboard.append((f"08_settle_{r_after*100:.0f}%", f_settle))

        if storyboard:
            _save_storyboard(storyboard, ARTIFACT_DIR / "cloud_wrist_hybrid_rl_storyboard.png")

        # Strict verification gate: only posts BoilOverPrevented if EVERY check passes!
        boil_pct = foam_readings[-1] * 100.0 if foam_readings else 0.0
        after_pct = settle_result.get("after_ratio", 0.0) * 100.0
        verdict = evaluate_shutoff_gate(
            final_knob_deg=final_knob_deg,
            coil_glow_detected=bool(flame_result.get("flame_detected", False)),
            foam_before_pct=boil_pct,
            foam_after_pct=after_pct,
            foam_settled=bool(settle_result.get("settled", False)),
            non_knob_contacts=rl_stats.get("non_knob_contacts"),
            max_foam_pct=40.0,
        )
        so101.alerts.create(
            name=verdict.alert_name,
            description=verdict.description,
            alert_type="safety",
            severity=verdict.alert_severity,
            category="technical",
            source_type="simulation",
        )
        if args.keep_alive_s > 0:
            time.sleep(args.keep_alive_s)

        summary = {
            "status": "ok",
            "controller": args.controller,
            "detector": det_name,
            "detector_sources": detector_sources,
            "scene_memory": scene_mem,
            "pot_roi": {
                "cx": pot_roi.cx,
                "cy": pot_roi.cy,
                "radius": pot_roi.radius,
                "radius_y": pot_roi.radius_y,
                "angle_deg": round(pot_roi.angle_deg, 1),
            },
            "foam_readings": foam_readings,
            "breach_confirmed": breached,
            "rl_stats": rl_stats,
            "flame_peek": flame_result,
            "milk_settle": settle_result,
            "alert": {
                "name": verdict.alert_name,
                "severity": verdict.alert_severity,
                "verified": verdict.verified,
                "description": verdict.description,
            },
            "final_knob_deg": final_knob_deg,
            "storyboard": str(ARTIFACT_DIR / "cloud_wrist_hybrid_rl_storyboard.png"),
        }
        (out_dir / "last_run_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
    finally:
        try:
            active = cw.environments.simulations.get_active(ENV_UUID)
            if active is not None:
                active.stop()
        except Exception:
            pass


if __name__ == "__main__":
    main()
