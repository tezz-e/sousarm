r"""Remote "Did I leave the gas on?" stove checker (wrist_cam + OpenCV/VLM).

Modes:
1. Offline image check (0 cloud credits):
   .\.venv\Scripts\python.exe scripts/check_stove.py --image artifacts/cloud_wrist_hybrid_rl/06_knob_off.png
2. Live Cyberwave check (optional --turn-off using GPU-parallel MJX Contact-RL!):
   .\.venv\Scripts\python.exe scripts/check_stove.py --live
   .\.venv\Scripts\python.exe scripts/check_stove.py --live --turn-off --keep-alive-s 15
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import sys
import time

import cv2
import numpy as np
from dotenv import load_dotenv

from sousarm.control.ik_solver import SO101IKSolver
from sousarm.perception.foam_detector import FoamDetector, PotROI, detect_pot_roi
from sousarm.perception.knob_inspector import FlameInspector, KnobInspector, KnobProfile, check_foam_settling
from sousarm.perception.wrist_scanner import compute_flame_peek_pose, compute_pot_watch_pose

_SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from eval_dgpo_pure_contact import ContactRLPolicy  # noqa: E402
from run_cyberwave_wrist_demo import (  # noqa: E402
    CALIBRATED_ROI_NORM,
    CW_POT_RIM_Z,
    CW_STOVE_Z_OFFSET,
    ENV_UUID,
    ORDER,
    SO101_TWIN_UUID,
    STOVE_TWIN_UUID,
    WRIST_CAM_TWIN_UUID,
    _read_fresh_frame,
    _run_pure_contact_rl_rollout,
    _set_twin_joints,
    _smooth_move,
    require_cyberwave_ids,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Check stove knob ON/OFF via wrist_cam + OpenCV.")
    ap.add_argument("--image", type=pathlib.Path, default=None, help="Offline knob image path (0 credits).")
    ap.add_argument("--flame-image", type=pathlib.Path, default=None, help="Offline flame-gap image path (0 credits).")
    ap.add_argument("--live", action="store_true", help="Inspect live inside Cyberwave Cloud MuJoCo.")
    ap.add_argument("--turn-off", action="store_true", help="With --live: turn knob OFF if detected ON.")
    ap.add_argument("--off-angle-deg", type=float, default=90.0, help="Calibrated OFF (0) fin axis angle in image.")
    ap.add_argument("--on-thresh-deg", type=float, default=18.0, help="Angle deviation treated as ON.")
    ap.add_argument("--use-led", action="store_true", help="Opt-in red LED check (disabled by default for real gas stoves).")
    # TODO(REMOVE_WHEN_CW_CREDITS_ENABLED): temporary Colab Qwen2.5-VL-3B bridge
    ap.add_argument("--use-colab-vlm", action="store_true", help="TEMPORARY: call Qwen2.5-VL-3B on Colab T4 for knob & flame checks.")
    ap.add_argument("--sim-init-knob-deg", type=float, default=90.0, help="Initial stove knob angle when testing --live.")
    ap.add_argument("--keep-alive-s", type=int, default=0)
    ap.add_argument("--out-overlay", type=pathlib.Path, default=pathlib.Path("artifacts/stove_check_overlay.png"))
    args = ap.parse_args()

    profile = KnobProfile(
        off_angle_deg=args.off_angle_deg,
        on_angle_thresh_deg=args.on_thresh_deg,
        use_led=args.use_led,
    )
    inspector = KnobInspector(profile=profile)
    flame_inspector = FlameInspector()

    if args.flame_image is not None:
        img = cv2.imread(str(args.flame_image))
        if img is None:
            raise FileNotFoundError(f"Could not read flame image: {args.flame_image}")
        fr = flame_inspector.inspect(img)
        args.out_overlay.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.out_overlay), flame_inspector.draw_overlay(img, fr))
        print(json.dumps({
            "mode": "offline_flame_image",
            "image": str(args.flame_image),
            "overlay": str(args.out_overlay),
            "flame_detected": fr.flame_detected,
            "blue_flame_ratio": fr.blue_flame_ratio,
            "orange_flame_ratio": fr.orange_flame_ratio,
            "confidence": fr.confidence,
            "reason": fr.reason,
        }, indent=2))
        return

    if args.image is not None:
        img = cv2.imread(str(args.image))
        if img is None:
            raise FileNotFoundError(f"Could not read image: {args.image}")
        reading = inspector.inspect(img)
        vis = inspector.draw_overlay(img, reading)
        args.out_overlay.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.out_overlay), vis)
        print(json.dumps({
            "mode": "offline_image",
            "image": str(args.image),
            "overlay": str(args.out_overlay),
            "is_on": reading.is_on,
            "pointer_axis_deg": reading.pointer_axis_deg,
            "deviation_from_off_deg": reading.deviation_from_off_deg,
            "fin_aspect_ratio": reading.fin_aspect_ratio,
            "led_red_ratio": reading.led_red_ratio,
            "confidence": reading.confidence,
            "reason": reading.reason,
        }, indent=2))
        return

    if not args.live:
        ap.error("Pass either --image <path> or --live")

    load_dotenv()
    assert os.getenv("CYBERWAVE_API_KEY"), "CYBERWAVE_API_KEY missing"
    require_cyberwave_ids()
    from cyberwave import Cyberwave
    from cyberwave.twin.capabilities import controllable_joint_names

    cw = Cyberwave()
    cw.affect("simulation", environment_id=ENV_UUID)
    so101 = cw.twin(twin_id=SO101_TWIN_UUID)
    stove = cw.twin(twin_id=STOVE_TWIN_UUID)
    wcam = cw.twin(twin_id=WRIST_CAM_TWIN_UUID)
    so101_names = sorted(controllable_joint_names(so101))

    ik = SO101IKSolver()
    r_high = ik.solve((0.030, 0.095, 0.175), (0.85, 0.0, -0.52), wrist_roll_rad=0.0, damping=0.015, axis_weight=0.12, pos_tol=0.015, axis_tol=0.30, max_iters=300, restarts=6)
    r_inspect = ik.solve((0.045, 0.095, 0.095), (1.0, 0.0, -0.08), wrist_roll_rad=0.0, q_init=r_high.joints_rad, damping=0.015, axis_weight=0.12, pos_tol=0.008, axis_tol=0.30, max_iters=300, restarts=6)
    q_inspect = {**r_inspect.joints_deg, "gripper": 58.0}
    peek = compute_flame_peek_pose(burner_xy=(0.240, 0.095), burner_top_z=0.080 + CW_STOVE_Z_OFFSET)
    r_flame = ik.solve(peek.cam_target_xyz, peek.view_dir_xyz, wrist_roll_rad=0.0, q_init=r_high.joints_rad, damping=0.015, axis_weight=0.12, pos_tol=0.015, axis_tol=0.30, max_iters=300, restarts=6)
    q_flame = {**r_flame.joints_deg, "gripper": 58.0}
    watch = compute_pot_watch_pose(pot_xy=(0.240, 0.095), pot_rim_z=CW_POT_RIM_Z, height_above_rim_m=0.10, standoff_x_m=0.16)
    r_watch = ik.solve(watch.cam_target_xyz, watch.view_dir_xyz, wrist_roll_rad=0.0, damping=0.015, axis_weight=0.12, pos_tol=0.015, axis_tol=0.30, max_iters=300, restarts=6)
    q_watch = {**r_watch.joints_deg, "gripper": 45.0}

    vlm_bridge = None
    if args.use_colab_vlm:
        from sousarm.perception.colab_vlm_bridge import ColabVLMBridge  # TODO(REMOVE_WHEN_CW_CREDITS_ENABLED)

        vlm_bridge = ColabVLMBridge()

    try:
        if vlm_bridge is not None:
            vlm_bridge.start()

        stove.joints.set({"stove_knob_joint": math.radians(args.sim_init_knob_deg), "foam_height_joint": 0.0}, degrees=False)
        cur = {**r_high.joints_deg, "gripper": 58.0}
        _set_twin_joints(so101, so101_names, cur)
        time.sleep(1.0)
        cur = _smooth_move(so101, so101_names, cur, q_inspect, steps=14, dt_s=0.07)
        frame = _read_fresh_frame(wcam, settle_s=0.9)
        if frame is None:
            raise RuntimeError("No frame returned by Cyberwave wrist_cam")

        reading = inspector.inspect(frame)
        vis = inspector.draw_overlay(frame, reading)
        args.out_overlay.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.out_overlay), vis)

        result = {
            "mode": "live_cyberwave",
            "initial_check": {
                "is_on": reading.is_on,
                "pointer_axis_deg": reading.pointer_axis_deg,
                "deviation_from_off_deg": reading.deviation_from_off_deg,
                "led_red_ratio": reading.led_red_ratio,
                "confidence": reading.confidence,
                "reason": reading.reason,
            },
            "overlay": str(args.out_overlay),
            "turned_off": False,
        }
        if vlm_bridge is not None:
            vr, vraw = vlm_bridge.inspect_knob(frame)
            result["initial_vlm_check"] = {
                "is_on": vr.is_on if vr else None,
                "pointer_axis_deg": vr.pointer_axis_deg if vr else None,
                "confidence": vr.confidence if vr else None,
                "reason": vr.reason if vr else None,
                "raw": vraw,
            }

        if reading.is_on and args.turn_off:
            policy = ContactRLPolicy(pathlib.Path("sousarm_knob_contact_rl_v2_weights.npz"))
            q_pre = {ORDER[i]: float(policy.pre_grasp_q_deg[i]) for i in range(6)}
            cur = _smooth_move(so101, so101_names, cur, q_pre, steps=10, dt_s=0.06)

            def _stream(q_dict: dict[str, float], knob_deg_update: float | None) -> None:
                _set_twin_joints(so101, so101_names, q_dict)
                if knob_deg_update is not None:
                    stove.joints.set({"stove_knob_joint": math.radians(knob_deg_update)}, degrees=False)
                time.sleep(0.10)

            rl_stats = _run_pure_contact_rl_rollout(policy, on_step=_stream)
            cur = rl_stats.pop("end_q_deg")
            cur = _smooth_move(so101, so101_names, cur, {**cur, "gripper": 62.0}, steps=8, dt_s=0.06)

            # Verification 1: Flame-peek pose between burner grate and pot bottom (NO LED assumption!)
            cur = _smooth_move(so101, so101_names, cur, q_flame, steps=12, dt_s=0.06)
            flame_frame = _read_fresh_frame(wcam, settle_s=0.8)
            if flame_frame is not None:
                gap_roi = FlameInspector.tight_under_pot_roi(flame_frame)
                fr = flame_inspector.inspect(flame_frame, roi_xyxy=gap_roi)
                flame_path = args.out_overlay.with_name(args.out_overlay.stem + "_flame_after.png")
                f_ov = flame_inspector.draw_overlay(flame_frame, fr)
                cv2.rectangle(f_ov, (gap_roi[0], gap_roi[1]), (gap_roi[2], gap_roi[3]), (0, 255, 255), 2)
                cv2.imwrite(str(flame_path), f_ov)
                result["flame_after_check"] = {
                    "flame_detected": fr.flame_detected,
                    "blue_flame_ratio": fr.blue_flame_ratio,
                    "orange_flame_ratio": fr.orange_flame_ratio,
                    "reason": fr.reason,
                    "overlay": str(flame_path),
                }
                if vlm_bridge is not None:
                    fv, fraw = vlm_bridge.inspect_flame(flame_frame)
                    result["flame_after_vlm_check"] = {
                        "flame_detected": fv.flame_detected if fv else None,
                        "confidence": fv.confidence if fv else None,
                        "reason": fv.reason if fv else None,
                        "raw": fraw,
                    }

            # Verification 2: Return to q_watch and check if milk foam stopped rising / settled
            cur = _smooth_move(so101, so101_names, cur, q_watch, steps=12, dt_s=0.06)
            wf1 = _read_fresh_frame(wcam, settle_s=0.6)
            time.sleep(1.2)
            wf2 = _read_fresh_frame(wcam, settle_s=0.6)
            if wf1 is not None and wf2 is not None:
                pot_roi = detect_pot_roi(wf1, fallback_norm=CALIBRATED_ROI_NORM, rim_scale=1.25)
                fdet = FoamDetector(pot_roi)
                r1 = fdet.analyze(wf1).foam_ratio
                r2 = fdet.analyze(wf2).foam_ratio
                settled, settle_reason = check_foam_settling(r1, r2)
                result["milk_settle_check"] = {"settled": settled, "reason": settle_reason}

            result["turned_off"] = True
            result["rl_stats"] = rl_stats

            so101.alerts.create(
                name="RemoteStoveCheck: Burner Detected ON & Turned OFF",
                description=f"initial={result['initial_check']}, rl={rl_stats}",
                alert_type="safety",
                severity="warning",
                category="technical",
                source_type="simulation",
            )

        if args.keep_alive_s > 0:
            time.sleep(args.keep_alive_s)
        print(json.dumps(result, indent=2))
    finally:
        if vlm_bridge is not None:
            vlm_bridge.stop()
        try:
            active = cw.environments.simulations.get_active(ENV_UUID)
            if active is not None:
                active.stop()
        except Exception:
            pass


if __name__ == "__main__":
    main()
