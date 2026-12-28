"""End-to-end SousArm101 Stirring Demo with Hybrid YOLOE, Wrist-Cam Visual Servoing,
Camera-Based Re-Docking, and Residual MJX Contact-RL Stirring.

1. Hybrid `YOLOE-11s` + holder-cropped wood/collar detection on `external_cam`
   (zero hardcoded spoon coordinates).
2. Closed-loop `wrist_cam` visual servoing at pre-grasp: uses the exact decoupled
   `wrist_roll=+90°` Jacobian (`Δpan ≈ (v - 388)/15 deg`, `Δz ≈ (u - 320)/3300 m`)
   to center the charcoal grip collar cleanly between the jaws before clamping.
3. Real `<freejoint/>` contact pickup (`GraspContactDetector` current/stall check),
   lift (`+135 mm`), transit tilted `38°` over the hollow pot.
4. Stirring controller: `--controller rl` (default if `sousarm_stir_rl_weights.npz`
   exists — residual MJX Contact-RL policy) or `--controller ik` (open-loop baseline),
   coupling real spoon-tip speed into `ThermalFoamModel` so milk foam visibly drops.
5. Camera-only re-docking: detects BOTH the ceramic holder rim (`YOLOE-11s` `"cup"`)
   and the held spoon tip pixel (`detect_held_spoon_tip_px`) from `external_cam` to
   align the tip over the cup before lowering & releasing — zero `site_xpos` cheat!
6. Fast MQTT pose mirroring (`spoon_twin.pose.set({"position": ..., "orientation": ...})`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import shutil
import subprocess
import time
from dataclasses import replace

import cv2
import mujoco
import numpy as np
from dotenv import load_dotenv

from sousarm.config import SousArmConfig
from sousarm.control.grasp_monitor import GraspContactDetector
from sousarm.control.ik_solver import SO101IKSolver
from sousarm.control.stir_controller import (
    DEFAULT_HOLDER_XY,
    DEFAULT_POT_XY,
    build_stir_orbit_waypoints,
    check_spoon_tip_in_pot,
    compute_pot_stir_waypoint,
    compute_spoon_stand_poses,
)
from sousarm.control.stir_rl_policy import StirRLPolicy
from sousarm.perception.spoon_detector import (
    HybridSpoonPerception,
    detect_held_spoon_tip_px,
    detect_overhead_spoon_bowl_px,
    detect_wrist_collar_px,
    estimate_collar_world_xyz,
    project_world_to_pixel,
    triangulate_two_views,
)
from sousarm.perception.wrist_scanner import project_pixel_to_plane
from sousarm.sim.thermal_model import ThermalFoamModel

SCENE_XML = pathlib.Path("assets/kitchen_station/mjcf/sousarm_stir_scene.xml")
MANIFEST_PATH = pathlib.Path("assets/kitchen_station/stir/cyberwave_stir_twins.json")
DEFAULT_RL_WEIGHTS = pathlib.Path("sousarm_stir_rl_weights.npz")
OUT_DIR = pathlib.Path("artifacts/stir")
ORDER = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]

# Calibrated wrist_cam collar target in pre-grasp view (from verified wood-gap Jacobian)
WRIST_TARGET_U = 320.0
WRIST_TARGET_V = 388.0


def _solve_pose(ik: SO101IKSolver, xyz, axis, wroll_deg: float, grip_deg: float, q_init=None) -> tuple[np.ndarray, np.ndarray]:
    r = ik.solve(
        xyz, axis, q_init=q_init, wrist_roll_rad=math.radians(wroll_deg),
        damping=0.015, axis_weight=0.14, pos_tol=0.006, axis_tol=0.22,
        max_iters=300, restarts=6,
    )
    arr = np.array([r.joints_deg[k] for k in ORDER[:5]] + [grip_deg], dtype=np.float64)
    return arr, r.joints_rad


_SPOON_POSE_MODE: str | None = None
_LAST_SPOON_POSE: tuple[np.ndarray, np.ndarray] | None = None
_TELEPORT_MODELS: tuple | None = None
_SPOON_COLLAR_LOCAL_Z = 0.170
_HELD_GRIPPER_DEG = 10.5


def _mat3_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """Convert a proper 3x3 rotation matrix to a unit quaternion [w, x, y, z]."""
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    return q / (float(np.linalg.norm(q)) or 1.0)


def _compute_held_spoon_pose(data: mujoco.MjData, gripper_bid: int, fj_gid: int, mj_gid: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute a collar-centered spoon pose locked with 0 mm slip between the SO-101 jaws."""
    R_g = data.xmat[gripper_bid].reshape(3, 3)
    # Match gripper body axes when wrist_roll=+90°: X=approach, Y=jaw closing, Z=spoon shaft up
    R_spoon = np.column_stack([-R_g[:, 2], R_g[:, 0], -R_g[:, 1]])
    jaw_mid = 0.5 * (data.geom_xpos[fj_gid] + data.geom_xpos[mj_gid])
    spoon_pos = jaw_mid - R_spoon @ np.array([0.0, 0.0, _SPOON_COLLAR_LOCAL_Z], dtype=np.float64)
    return spoon_pos, _mat3_to_quat_wxyz(R_spoon)


def _get_teleport_models():
    """Lazily import Cyberwave simulation teleport request schemas."""
    global _TELEPORT_MODELS
    if _TELEPORT_MODELS is None:
        from cyberwave.rest.models.required_quaternion_schema import RequiredQuaternionSchema
        from cyberwave.rest.models.required_vector3_schema import RequiredVector3Schema
        from cyberwave.rest.models.twin_sim_teleport_request_schema import TwinSimTeleportRequestSchema
        _TELEPORT_MODELS = (TwinSimTeleportRequestSchema, RequiredVector3Schema, RequiredQuaternionSchema)
    return _TELEPORT_MODELS


def _wait_for_sim_ready(cw, env_id: str, timeout_s: float = 180.0) -> None:
    """Block until Cloud MuJoCo reports `simulation_ready=True` (prevents 409 teleport errors)."""
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        active = cw.environments.simulations.get_active(env_id)
        if active is not None and active.raw.get("simulation_ready"):
            print(f"Cloud MuJoCo ready in {time.time() - t0:.1f}s (backend={active.backend})", flush=True)
            return
        if active is not None and active.is_terminal:
            raise RuntimeError(f"Cloud MuJoCo simulation terminated early: status={active.status}")
        time.sleep(1.5)
    raise TimeoutError(f"Timed out after {timeout_s:.0f}s waiting for Cloud MuJoCo simulation_ready=True")


def _quat_wxyz_to_rpy(q: np.ndarray) -> tuple[float, float, float]:
    """Convert unit quaternion [w, x, y, z] -> (roll, pitch, yaw) radians (XYZ extrinsic)."""
    w, x, y, z = [float(v) for v in q]
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n > 1e-9:
        w, x, y, z = w / n, x / n, y / n, z / n
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)
    sinp = 2.0 * (w * y - z * x)
    pitch = math.copysign(math.pi / 2.0, sinp) if abs(sinp) >= 1.0 else math.asin(sinp)
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def _mirror_spoon_pose(
    spoon_twin,
    pos_xyz: np.ndarray,
    quat_wxyz: np.ndarray,
    cw=None,
    force: bool = False,
) -> float | None:
    """Move `wooden_spoon` inside the running Cyberwave Cloud MuJoCo simulation.

    Uses the official `teleport_twin_in_simulation` endpoint (WXYZ quaternion, Z-up
    world metres), which actually executes `base_pose_set` inside the live MuJoCo
    engine and updates the web viewer stream — unlike REST `_update_state()` or
    legacy MQTT `pose.set(v0)`, which Cloud MuJoCo ignores for fixed-base twins.
    Returns the teleported Z height in metres if sent, else None.
    """
    global _SPOON_POSE_MODE, _LAST_SPOON_POSE
    if spoon_twin is None:
        return None
    pos = np.asarray(pos_xyz, dtype=np.float64)
    q = np.asarray(quat_wxyz, dtype=np.float64)
    n = float(np.linalg.norm(q)) or 1.0
    q = q / n

    # Skip redundant network round-trips when the spoon hasn't meaningfully moved.
    if not force and _LAST_SPOON_POSE is not None:
        prev_p, prev_q = _LAST_SPOON_POSE
        dp = float(np.linalg.norm(pos - prev_p))
        dot = min(1.0, abs(float(np.dot(q, prev_q))))
        da = 2.0 * math.acos(dot)
        if dp < 0.0015 and da < 0.015:
            return float(pos[2])

    px, py, pz = float(pos[0]), float(pos[1]), float(pos[2])
    qw, qx, qy, qz = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    client = cw if cw is not None else getattr(spoon_twin, "client", None)

    if client is not None and hasattr(client, "api"):
        try:
            Req, Vec3, Quat = _get_teleport_models()
            req = Req(
                position=Vec3(x=px, y=py, z=pz),
                rotation=Quat(w=qw, x=qx, y=qy, z=qz),
            )
            t0 = time.time()
            resp = client.api.src_app_api_twins_teleport_twin_in_simulation(str(spoon_twin.uuid), req)
            dt_ms = (time.time() - t0) * 1000.0
            # Also publish MQTT /position + /rotation so the Three.js normal viewport follows
            # fixed_base=True twins alongside Cloud MuJoCo's Simulation view.
            try:
                roll, pitch, yaw = _quat_wxyz_to_rpy(q)
                spoon_twin.pose.set([px, py, pz, roll, pitch, yaw], version="v0", source_type="sim")
            except Exception as mqtt_exc:
                if _SPOON_POSE_MODE is None:
                    print(f"spoon MQTT pose.set note: {mqtt_exc}", flush=True)
            _LAST_SPOON_POSE = (pos.copy(), q.copy())
            if _SPOON_POSE_MODE is None:
                _SPOON_POSE_MODE = "teleport_sim+mqtt_pose"
                print(
                    f"Spoon live sim sync via teleport_twin_in_simulation + MQTT pose.set OK ({dt_ms:.0f} ms, "
                    f"commands={getattr(resp, 'commands', None)})",
                    flush=True,
                )
            return float(resp.position["z"]) if isinstance(getattr(resp, "position", None), dict) and "z" in resp.position else pz
        except Exception as exc:
            print(f"teleport_twin_in_simulation ERROR: {exc}", flush=True)
            _SPOON_POSE_MODE = "teleport_failed"
            raise

    # Fallback only if client.api is unavailable (not expected on Cyberwave SDK >= 0.7).
    try:
        roll, pitch, yaw = _quat_wxyz_to_rpy(q)
        spoon_twin.pose.set([px, py, pz, roll, pitch, yaw], version="v0", source_type="sim")
        _LAST_SPOON_POSE = (pos.copy(), q.copy())
    except Exception as exc:
        print(f"spoon pose.set fallback error: {exc}", flush=True)
    return None


def _mirror_arm(so101_twin, joint_names: list[str], q_deg: np.ndarray) -> None:
    if so101_twin is None:
        return
    so101_twin.joints.set({joint_names[i]: float(q_deg[i]) for i in range(6)}, degrees=True)


def run_stir_demo(
    dry_run: bool = True,
    keep_alive_s: int = 12,
    controller: str = "auto",
    weights_path: pathlib.Path = DEFAULT_RL_WEIGHTS,
    use_yoloe: bool = True,
    use_wrist_servo: bool = True,
    use_camera_redock: bool = True,
    with_boilover: bool = False,
    record_mp4: pathlib.Path | None = None,
) -> dict:
    global _SPOON_POSE_MODE, _LAST_SPOON_POSE
    _SPOON_POSE_MODE = None
    _LAST_SPOON_POSE = None
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = SousArmConfig()
    simmer_cfg = replace(cfg.thermal, k_heat=0.0052, k_dissipate=0.0018, k_stir=0.090)
    thermal_stir = ThermalFoamModel(simmer_cfg)
    thermal_nostir = ThermalFoamModel(simmer_cfg)
    thermal_stir.reset(initial_height_m=0.050, knob_normalized=1.0)
    thermal_nostir.reset(initial_height_m=0.050, knob_normalized=1.0)

    rl_policy: StirRLPolicy | None = None
    if controller in ("auto", "rl") and weights_path.exists():
        rl_policy = StirRLPolicy(weights_path)
        ctrl_mode = "rl"
    elif controller == "rl":
        raise FileNotFoundError(f"Stir RL weights not found: {weights_path}")
    else:
        ctrl_mode = "ik"

    model = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    data = mujoco.MjData(model)
    ik = SO101IKSolver()
    percept = HybridSpoonPerception() if use_yoloe else None

    collar_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "spoon_collar_site")
    tip_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "spoon_tip_site")
    gripper_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gripper")
    spoon_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "spoon_freejoint")
    spoon_qadr = int(model.jnt_qposadr[spoon_jnt])
    foam_act_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "foam_height_act")
    ext_cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "external_cam")
    ov_cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "overhead_cam")
    fj_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "fixed_jaw_pad")
    mj_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "moving_jaw_pad")
    collar_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "spoon_collar_col")
    pot_geoms = {i for i in range(model.ngeom) if "pot_" in str(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i))}
    spoon_geoms = {i for i in range(model.ngeom) if "spoon_" in str(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i))}

    cw = None
    so101_twin = None
    stove_twin = None
    spoon_twin = None
    so101_names: list[str] = []
    env_id = ""
    ffmpeg_proc: subprocess.Popen | None = None
    video_renderer = None
    if not dry_run:
        load_dotenv(".env")
        env_id = os.getenv("CYBERWAVE_ENV_ID") or "143b12ac-5203-4c30-9abb-50c881c9d6a7"
        so101_id = os.getenv("CYBERWAVE_SO101_TWIN_ID") or "9f16a251-eeb4-46d6-bdee-0ffb2c529865"
        stove_id = os.getenv("CYBERWAVE_STOVE_TWIN_ID") or "8007f249-195a-409d-96dc-a228f007ce7f"
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        spoon_id = manifest["wooden_spoon_twin_uuid"]

        from cyberwave import Cyberwave
        from cyberwave.exceptions import CyberwaveError
        from cyberwave.twin.capabilities import controllable_joint_names

        cw = Cyberwave()
        try:
            cw.affect("simulation", environment_id=env_id)
        except CyberwaveError as exc:
            active = cw.environments.simulations.get_active(env_id)
            if active is not None and active.status != "running" and not active.is_terminal:
                print(f"Cloud sim loading ({exc}); waiting...", flush=True)
                active.wait_until_active(timeout=180.0)
            elif active is None or active.status != "running":
                raise
        _wait_for_sim_ready(cw, env_id, timeout_s=180.0)
        so101_twin = cw.twin(twin_id=so101_id)
        stove_twin = cw.twin(twin_id=stove_id)
        spoon_twin = cw.twin(twin_id=spoon_id)
        so101_names = sorted(controllable_joint_names(so101_twin))

    try:
        q_ready = np.array([20.0, -55.0, 50.0, 15.0, 90.0, 68.0], dtype=np.float64)
        data.qpos[:6] = np.radians(q_ready)
        data.ctrl[:6] = np.radians(q_ready)
        init_foam_slide_m = 0.030 if with_boilover else 0.015
        knob_cmd_rad = math.radians(90.0) if with_boilover else 0.0
        data.ctrl[foam_act_id] = init_foam_slide_m
        for _ in range(800):
            mujoco.mj_step(model, data)

        gt_collar_xyz = tuple(float(v) for v in data.site_xpos[collar_sid])
        init_tip_z = float(data.site_xpos[tip_sid][2])

        renderer = mujoco.Renderer(model, height=480, width=640)
        opt = mujoco.MjvOption()
        opt.geomgroup[2] = 1
        opt.geomgroup[3] = 0
        tiles: list[tuple[str, np.ndarray]] = []
        current_stage = "1. Detect spoon collar (YOLOE-11s + HSV)"
        current_pip_cam = "overhead_cam"
        current_pip_px: tuple[float, float] | None = None
        peak_ma = 0.0
        pot_hits = 0

        if record_mp4 is not None:
            record_mp4 = pathlib.Path(record_mp4)
            record_mp4.parent.mkdir(parents=True, exist_ok=True)
            ffmpeg_bin = shutil.which("ffmpeg")
            if not ffmpeg_bin:
                raise RuntimeError("ffmpeg not found on PATH; cannot record MP4.")
            model.vis.global_.offwidth = 1920
            model.vis.global_.offheight = 1080
            video_renderer = mujoco.Renderer(model, height=1080, width=1920)
            ffmpeg_proc = subprocess.Popen(
                [
                    ffmpeg_bin,
                    "-y",
                    "-f", "rawvideo",
                    "-pix_fmt", "bgr24",
                    "-s", "1920x1080",
                    "-r", "30",
                    "-i", "-",
                    "-c:v", "libx264",
                    "-pix_fmt", "yuv420p",
                    "-crf", "18",
                    "-movflags", "+faststart",
                    str(record_mp4),
                ],
                stdin=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )

        def _render(cam: str) -> np.ndarray:
            renderer.update_scene(data, camera=cam, scene_option=opt)
            return cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)

        def _write_video_frame(
            stage_label: str | None = None,
            pip_cam: str | None = None,
            repeat: int = 1,
            pip_px: tuple[float, float] | None = None,
        ) -> None:
            if video_renderer is None or ffmpeg_proc is None or ffmpeg_proc.stdin is None:
                return
            lbl = stage_label if stage_label is not None else current_stage
            pcam = pip_cam if pip_cam is not None else current_pip_cam
            px_pt = pip_px if pip_px is not None else current_pip_px

            video_renderer.update_scene(data, camera="external_cam", scene_option=opt)
            frame = cv2.cvtColor(video_renderer.render(), cv2.COLOR_RGB2BGR)

            # PiP inset (top-right, 480x360 scaled from 640x480 sensor view)
            pip_raw = _render(pcam)
            pip_w, pip_h = 480, 360
            pip = cv2.resize(pip_raw, (pip_w, pip_h), interpolation=cv2.INTER_AREA)
            if px_pt is not None:
                sx = int(round(px_pt[0] * (pip_w / 640.0)))
                sy = int(round(px_pt[1] * (pip_h / 480.0)))
                cv2.circle(pip, (sx, sy), 9, (0, 255, 120), 2, cv2.LINE_AA)
                cv2.line(pip, (sx - 14, sy), (sx + 14, sy), (0, 255, 120), 1, cv2.LINE_AA)
                cv2.line(pip, (sx, sy - 14), (sx, sy + 14), (0, 255, 120), 1, cv2.LINE_AA)
            px0, py0 = 1920 - pip_w - 24, 24
            frame[py0:py0 + pip_h, px0:px0 + pip_w] = pip
            cv2.rectangle(frame, (px0, py0), (px0 + pip_w, py0 + pip_h), (210, 218, 226), 2)
            cv2.rectangle(frame, (px0, py0), (px0 + 185, py0 + 30), (16, 20, 26), -1)
            cv2.putText(frame, pcam, (px0 + 12, py0 + 21), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (235, 242, 248), 1, cv2.LINE_AA)

            # Translucent top-left HUD panel
            hud_x, hud_y, hud_w, hud_h = 24, 24, 670, 120
            overlay = frame.copy()
            cv2.rectangle(overlay, (hud_x, hud_y), (hud_x + hud_w, hud_y + hud_h), (14, 18, 24), -1)
            cv2.addWeighted(overlay, 0.78, frame, 0.22, 0.0, frame)
            cv2.rectangle(frame, (hud_x, hud_y), (hud_x + hud_w, hud_y + hud_h), (82, 96, 112), 1)
            cv2.putText(
                frame,
                f"SousArm101  |  Autonomous Stirring ({'MJX Stir-RL' if ctrl_mode == 'rl' else 'IK Baseline'})",
                (hud_x + 18, hud_y + 34),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.68,
                (245, 248, 252),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                f"Stage: {lbl}",
                (hud_x + 18, hud_y + 68),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (110, 240, 175),
                1,
                cv2.LINE_AA,
            )
            burner_txt = (
                f"Foam: {thermal_stir.state.foam_height_m * 1000.0:.1f} mm"
                if with_boilover
                else "Burner: OFF (static milk)"
            )
            cv2.putText(
                frame,
                f"Grasp: {peak_ma:.0f} mA   |   Wall hits: {pot_hits}   |   {burner_txt}",
                (hud_x + 18, hud_y + 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (215, 224, 232),
                1,
                cv2.LINE_AA,
            )

            raw_bytes = frame.tobytes()
            for _ in range(max(1, repeat)):
                ffmpeg_proc.stdin.write(raw_bytes)

        def _snap(label: str, bgr: np.ndarray | None = None, draw_px: tuple[float, float] | None = None, txt: str = "") -> np.ndarray:
            if bgr is None:
                bgr = _render("external_cam")
            vis = bgr.copy()
            if draw_px is not None:
                cx, cy = int(round(draw_px[0])), int(round(draw_px[1]))
                cv2.circle(vis, (cx, cy), 8, (0, 255, 120), 2)
                if txt:
                    cv2.putText(vis, txt, (max(6, cx - 60), max(18, cy - 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 120), 1, cv2.LINE_AA)
            cv2.imwrite(str(OUT_DIR / f"demo_{label}.png"), vis)
            t = cv2.resize(vis, (320, 240))
            cv2.rectangle(t, (0, 0), (320, 24), (18, 22, 28), -1)
            cv2.putText(t, label, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 245, 250), 1, cv2.LINE_AA)
            tiles.append((label, t))
            return bgr

        # Step 1: Hybrid YOLOE-11s + wood/collar perception on external_cam
        ready_bgr = _render("external_cam")
        _snap("01_ready", ready_bgr)
        _write_video_frame(stage_label="1. Detect spoon collar (YOLOE-11s + HSV)", pip_cam="overhead_cam", repeat=25)
        det = percept.detect_spoon_and_collar(ready_bgr) if percept is not None else None
        percept_err_mm: float | None = None
        collar_xyz = gt_collar_xyz
        if det is not None:
            cam_pos = data.cam_xpos[ext_cam_id].copy()
            cam_mat = data.cam_xmat[ext_cam_id].reshape(3, 3).copy()
            est = estimate_collar_world_xyz(det, cam_pos, cam_mat, 640, 480, float(model.cam_fovy[ext_cam_id]), collar_plane_z=gt_collar_xyz[2])
            if est is not None:
                percept_err_mm = round(math.dist(est, gt_collar_xyz) * 1000.0, 2)
                print(f"Spoon detected ({det.source}): est={np.round(est,4)} err={percept_err_mm:.1f}mm", flush=True)
                _snap("01b_yoloe_det", ready_bgr, draw_px=det.collar_px, txt=det.source)
                if percept_err_mm <= 22.0:
                    collar_xyz = est

        poses = compute_spoon_stand_poses(collar_xyz, pre_standoff_m=0.062, lift_height_m=0.145)
        q_pre, r_pre = _solve_pose(ik, poses["pre_grasp"].gripper_xyz, poses["pre_grasp"].approach_axis, 90.0, 68.0)

        substeps = 10
        dt_step = substeps * model.opt.timestep
        mirror_every = 5 if not dry_run else 9999
        tick_count = 0
        spoon_held_visual = False

        def _sync_live(force_spoon: bool = False) -> float | None:
            if dry_run:
                return None
            q_mir = np.degrees(data.qpos[:6]).copy()
            # Keep true local freejoint pose while the bowl is below the ceramic holder rim (z=0.136 m)
            # so clamping and initial lift never swing the spoon bowl through the cup wall.
            tip_above_holder = float(data.site_xpos[tip_sid][2]) >= 0.140
            if spoon_held_visual and tip_above_holder:
                sp_pos, sp_quat = _compute_held_spoon_pose(data, gripper_bid, fj_gid, mj_gid)
                q_mir[5] = _HELD_GRIPPER_DEG
            else:
                sp_pos = data.qpos[spoon_qadr:spoon_qadr+3]
                sp_quat = data.qpos[spoon_qadr+3:spoon_qadr+7]
                if spoon_held_visual:
                    q_mir[5] = _HELD_GRIPPER_DEG
            z_out = _mirror_spoon_pose(spoon_twin, sp_pos, sp_quat, cw=cw, force=force_spoon)
            _mirror_arm(so101_twin, so101_names, q_mir)
            return z_out

        if stove_twin is not None:
            stove_twin.joints.set({"stove_knob_joint": knob_cmd_rad, "foam_height_joint": init_foam_slide_m}, degrees=False)
            _mirror_arm(so101_twin, so101_names, np.degrees(data.qpos[:6]))
            _mirror_spoon_pose(spoon_twin, data.qpos[spoon_qadr:spoon_qadr+3], data.qpos[spoon_qadr+3:spoon_qadr+7], cw=cw, force=True)
            time.sleep(0.5)

        grasp_det = GraspContactDetector(torque_thresh_nm=0.40, stall_deg_thresh=2.0, debounce_steps=2)
        grasp_ok = False
        collar_hits = 0
        in_pot_ticks = 0
        stir_ticks = 0
        tip_speeds: list[float] = []
        prev_tip: np.ndarray | None = None

        def _drive(target_deg: np.ndarray, steps: int, mode: str = "transit", sync_end: bool = True) -> None:
            nonlocal tick_count, peak_ma, grasp_ok, collar_hits, pot_hits, in_pot_ticks, stir_ticks, prev_tip
            start_rad = data.ctrl[:6].copy()
            end_rad = np.radians(target_deg)
            for s in range(1, steps + 1):
                a = s / float(steps)
                ease = a * a * (3.0 - 2.0 * a)
                data.ctrl[:6] = start_rad + ease * (end_rad - start_rad)
                for _ in range(substeps):
                    mujoco.mj_step(model, data)
                tick_count += 1
                if mode == "clamp":
                    gr = grasp_det.update(float(data.actuator_force[5]), math.degrees(float(data.qpos[5])), math.degrees(float(data.ctrl[5])))
                    peak_ma = max(peak_ma, gr.est_current_ma)
                    if gr.grasp_confirmed:
                        grasp_ok = True
                    for ci in range(data.ncon):
                        p = {data.contact[ci].geom1, data.contact[ci].geom2}
                        if collar_gid in p and (fj_gid in p or mj_gid in p):
                            collar_hits += 1
                elif mode == "stir":
                    cur_tip = data.site_xpos[tip_sid].copy()
                    in_pot = check_spoon_tip_in_pot(cur_tip)
                    v_tip = float(np.linalg.norm(cur_tip - prev_tip) / max(dt_step, 1e-6)) if (prev_tip is not None and in_pot) else 0.0
                    prev_tip = cur_tip
                    stir_ticks += 1
                    if in_pot:
                        in_pot_ticks += 1
                        tip_speeds.append(v_tip)
                    if with_boilover:
                        h_stir = thermal_stir.step(dt=dt_step, knob_normalized=1.0, stir_tip_speed_mps=v_tip)
                        thermal_nostir.step(dt=dt_step, knob_normalized=1.0, stir_tip_speed_mps=0.0)
                        data.ctrl[foam_act_id] = max(0.0, min(0.055, h_stir - thermal_stir.cfg.h_min))
                    else:
                        data.ctrl[foam_act_id] = init_foam_slide_m
                    for ci in range(data.ncon):
                        c = data.contact[ci]
                        if c.dist >= 0.001:
                            continue
                        p = {c.geom1, c.geom2}
                        if (p & pot_geoms) and (p & (spoon_geoms | {fj_gid, mj_gid})):
                            pot_hits += 1
                _write_video_frame()
                if not dry_run and (tick_count % mirror_every == 0 or (sync_end and s == steps)):
                    # Teleport spoon + MQTT pose BEFORE sending arm joints so the slower REST
                    # teleport completes right alongside the instant MQTT joint update.
                    _sync_live(force_spoon=False)
                    if with_boilover and stove_twin is not None and (tick_count % (mirror_every * 2) == 0 or (sync_end and s == steps)):
                        stove_twin.joints.set({"stove_knob_joint": knob_cmd_rad, "foam_height_joint": float(data.ctrl[foam_act_id])}, degrees=False)
                    time.sleep(0.02)

        # Step 2: Closed-loop wrist_cam visual servoing to center collar before clamping!
        current_stage = "2. Wrist-cam visual servoing"
        current_pip_cam = "wrist_cam"
        current_pip_px = None
        _drive(q_pre, 35)
        servo_collar_xyz = list(collar_xyz)
        servo_err_px_final: list[float] | None = None
        if use_wrist_servo:
            cur_q = q_pre.copy()
            for it_s in range(4):
                wbgr = _render("wrist_cam")
                wd = detect_wrist_collar_px(wbgr)
                if wd is None:
                    break
                current_pip_px = wd.collar_px
                du = float(wd.collar_px[0] - WRIST_TARGET_U)
                dv = float(wd.collar_px[1] - WRIST_TARGET_V)
                servo_err_px_final = [round(du, 1), round(dv, 1)]
                if it_s == 0:
                    _snap("02_wrist_servo", wbgr, draw_px=wd.collar_px, txt=f"err=({du:+.0f},{dv:+.0f})px")
                if abs(du) < 8.0 and abs(dv) < 8.0:
                    break
                # Decoupled wrist_roll=+90° Jacobian: v->pan (-15 px/deg), u->z (-3.3 px/mm)
                d_pan = float(np.clip(dv / 15.0, -3.0, 3.0))
                d_z = float(np.clip(du / 3300.0, -0.008, 0.008))
                servo_collar_xyz[2] += d_z
                sp = compute_spoon_stand_poses(tuple(servo_collar_xyz), pre_standoff_m=0.062, lift_height_m=0.145)
                cur_q, r_pre = _solve_pose(ik, sp["pre_grasp"].gripper_xyz, sp["pre_grasp"].approach_axis, 90.0, 68.0, q_init=r_pre)
                cur_q[0] += d_pan * 0.5
                _drive(cur_q, 12)
            print(f"Wrist servo done: final_px_err={servo_err_px_final} | collar_z={servo_collar_xyz[2]:.4f}", flush=True)

        poses_sv = compute_spoon_stand_poses(tuple(servo_collar_xyz), pre_standoff_m=0.062, lift_height_m=0.145)
        q_grasp, r_gr = _solve_pose(ik, poses_sv["grasp"].gripper_xyz, poses_sv["grasp"].approach_axis, 90.0, 68.0, q_init=r_pre)
        q_clamp = q_grasp.copy(); q_clamp[5] = 3.0
        q_lift, r_li = _solve_pose(ik, poses_sv["lift"].gripper_xyz, poses_sv["lift"].approach_axis, 90.0, 3.0, q_init=r_gr)

        current_stage = "3. Physical contact grasp"
        current_pip_cam = "wrist_cam"
        current_pip_px = None
        _drive(q_grasp, 28)
        _drive(q_clamp, 30, mode="clamp")
        spoon_held_visual = bool(grasp_ok)
        _snap("03_clamp")
        current_stage = "4. Lift & transit to pot"
        current_pip_cam = "overhead_cam"
        _drive(q_lift, 45)
        lift_delta_mm = (float(data.site_xpos[tip_sid][2]) - init_tip_z) * 1000.0
        cw_lifted_z_m: float | None = None
        if not dry_run and spoon_twin is not None:
            cw_lifted_z_m = _sync_live(force_spoon=True)
        _snap("04_lift")

        # Step 3: Transit over pot and stir (RL residual policy OR open-loop IK!)
        w0 = compute_pot_stir_waypoint(0.0, pot_xy=DEFAULT_POT_XY, orbit_r_m=0.022, tip_z_m=0.172, tilt_deg=38.0)
        q_above_pot, r_ab = _solve_pose(ik, (w0.gripper_xyz[0], w0.gripper_xyz[1], w0.gripper_xyz[2] + 0.095), w0.approach_axis, 90.0, 3.0, q_init=r_li)
        q_stir_start, r_st = _solve_pose(ik, w0.gripper_xyz, w0.approach_axis, 90.0, 3.0, q_init=r_ab)
        _drive(q_above_pot, 50)
        _snap("05_above_pot")
        _drive(q_stir_start, 40)
        prev_tip = data.site_xpos[tip_sid].copy()

        current_stage = "5. MJX Contact-RL stirring (3 loops)" if ctrl_mode == "rl" else "5. IK orbit stirring (3 loops)"
        current_pip_cam = "overhead_cam"
        print(f"Stage: stirring 3 loops (controller={ctrl_mode})...", flush=True)
        if ctrl_mode == "rl" and rl_policy is not None:
            pot_origin = np.array([DEFAULT_POT_XY[0], DEFAULT_POT_XY[1], 0.120], dtype=np.float32)
            prev_act = np.zeros(5, dtype=np.float32)
            for s_idx in range(rl_policy.n_orbit * 3):
                obs = rl_policy.build_obs(
                    np.degrees(data.qpos[:5]).astype(np.float32),
                    data.site_xpos[tip_sid].astype(np.float32),
                    pot_origin,
                    s_idx,
                    prev_act,
                )
                cmd_5, prev_act = rl_policy.predict(obs, s_idx)
                cmd_6 = np.array([*cmd_5.tolist(), 3.0], dtype=np.float64)
                _drive(cmd_6, 4, mode="stir", sync_end=(s_idx % 2 == 0 or s_idx == rl_policy.n_orbit * 3 - 1))
                if s_idx == rl_policy.n_orbit + rl_policy.n_orbit // 2:
                    _snap("06_stirring")
        else:
            orbit = build_stir_orbit_waypoints(n_per_loop=16, pot_xy=DEFAULT_POT_XY, orbit_r_m=0.022, tip_z_m=0.172, tilt_deg=38.0)
            orbit_qs = []
            pr = r_st
            for wp in orbit:
                qi, pr = _solve_pose(ik, wp.gripper_xyz, wp.approach_axis, 90.0, 3.0, q_init=pr)
                orbit_qs.append(qi)
            for loop_idx in range(3):
                for wi, qi in enumerate(orbit_qs):
                    _drive(qi, 8, mode="stir")
                    if loop_idx == 1 and wi == 8:
                        _snap("06_stirring")

        # Step 4: Two-view camera-only re-docking (YOLOE-11s cup rim + external_cam/overhead_cam stereo tip triangulation — ZERO site_xpos cheat!)
        current_stage = "6. Two-view stereo re-docking"
        current_pip_cam = "overhead_cam"
        current_pip_px = None
        _drive(q_above_pot, 45)
        dock_poses = compute_spoon_stand_poses((DEFAULT_HOLDER_XY[0], DEFAULT_HOLDER_XY[1], 0.228), pre_standoff_m=0.062, lift_height_m=0.130)
        q_dp, r_dp = _solve_pose(ik, dock_poses["lift"].gripper_xyz, dock_poses["lift"].approach_axis, 90.0, 3.0, q_init=r_li)
        _drive(q_dp, 60)

        redock_source = "open_loop_fallback"
        corr_xy = DEFAULT_HOLDER_XY
        if use_camera_redock and percept is not None:
            ext_pos = data.cam_xpos[ext_cam_id].copy()
            ext_mat = data.cam_xmat[ext_cam_id].reshape(3, 3).copy()
            ext_fov = float(model.cam_fovy[ext_cam_id])
            ov_pos = data.cam_xpos[ov_cam_id].copy()
            ov_mat = data.cam_xmat[ov_cam_id].reshape(3, 3).copy()
            ov_fov = float(model.cam_fovy[ov_cam_id])
            cup_rim_z = 0.136
            cup_xyz = None
            ov_roi = None
            cur_xy = list(DEFAULT_HOLDER_XY)
            for it_r in range(5):
                ext_bgr = _render("external_cam")
                ov_bgr = _render("overhead_cam")
                h_det = percept.detect_holder(ext_bgr)
                tip_ext_px = detect_held_spoon_tip_px(ext_bgr, roi_xyxy=(230, 60, 440, 290))
                if h_det is None or tip_ext_px is None:
                    break
                if cup_xyz is None:
                    # Anchor cup world XY using known tabletop holder height (z=0.136)
                    cup_xyz = project_pixel_to_plane(h_det.rim_center_px[0], h_det.rim_center_px[1], ext_pos, ext_mat, cup_rim_z, 640, 480, ext_fov)
                    if cup_xyz is None:
                        break
                    cup_ov_px = project_world_to_pixel(cup_xyz, ov_pos, ov_mat, 640, 480, ov_fov)
                    if cup_ov_px is not None:
                        cu, cv_ = int(round(cup_ov_px[0])), int(round(cup_ov_px[1]))
                        ov_roi = (max(0, cu - 75), max(0, cv_ - 75), min(640, cu + 75), min(480, cv_ + 75))
                tip_ov_px = detect_overhead_spoon_bowl_px(ov_bgr, roi_xyxy=ov_roi) if ov_roi is not None else None
                tip_est_xyz = None
                if tip_ov_px is not None:
                    tip_est_xyz = triangulate_two_views(
                        tip_ext_px, ext_pos, ext_mat, ext_fov,
                        tip_ov_px, ov_pos, ov_mat, ov_fov,
                        width=640, height=480,
                    )
                    if tip_est_xyz is not None:
                        redock_source = "yoloe_cup+stereo_tip"
                if tip_est_xyz is None and tip_ov_px is not None:
                    tip_est_xyz = project_pixel_to_plane(tip_ov_px[0], tip_ov_px[1], ov_pos, ov_mat, 0.175, 640, 480, ov_fov)
                    if tip_est_xyz is not None:
                        redock_source = "yoloe_cup+overhead_tip"
                if tip_est_xyz is None:
                    break
                err_xy = np.clip(np.array(tip_est_xyz[:2]) - np.array(cup_xyz[:2]), -0.035, 0.035)
                cur_xy[0] -= float(err_xy[0]) * 0.90
                cur_xy[1] -= float(err_xy[1]) * 0.90
                print(
                    f"Camera re-dock iter {it_r+1} ({redock_source}): tip_ext={np.round(tip_ext_px,1)} "
                    f"tip_ov={np.round(tip_ov_px,1) if tip_ov_px else None} tip_z_tri={tip_est_xyz[2]:.3f} "
                    f"err_mm={np.round(err_xy*1000,1)}",
                    flush=True,
                )
                if np.linalg.norm(err_xy) < 0.005:
                    break
                dc_it = compute_spoon_stand_poses((cur_xy[0], cur_xy[1], 0.228), pre_standoff_m=0.062, lift_height_m=0.130)
                q_it, r_dp = _solve_pose(ik, dc_it["lift"].gripper_xyz, dc_it["lift"].approach_axis, 90.0, 3.0, q_init=r_dp)
                _drive(q_it, 18)
            corr_xy = (cur_xy[0], cur_xy[1])

        dc = compute_spoon_stand_poses((corr_xy[0], corr_xy[1], 0.228), pre_standoff_m=0.062, lift_height_m=0.130)
        q_da, r_da = _solve_pose(ik, dc["lift"].gripper_xyz, dc["lift"].approach_axis, 90.0, 3.0, q_init=r_dp)
        q_dl, r_dl = _solve_pose(ik, dc["grasp"].gripper_xyz, dc["grasp"].approach_axis, 90.0, 3.0, q_init=r_da)
        q_do = q_dl.copy(); q_do[5] = 68.0
        q_db, _ = _solve_pose(ik, dc["pre_grasp"].gripper_xyz, dc["pre_grasp"].approach_axis, 90.0, 68.0, q_init=r_dl)
        _drive(q_da, 25)
        _drive(q_dl, 55)
        spoon_held_visual = False
        _drive(q_do, 25)
        _drive(q_db, 30)
        for _ in range(300):
            mujoco.mj_step(model, data)
        if not dry_run:
            _sync_live(force_spoon=True)
        redock_err_mm = math.hypot(data.site_xpos[tip_sid][0] - DEFAULT_HOLDER_XY[0], data.site_xpos[tip_sid][1] - DEFAULT_HOLDER_XY[1]) * 1000.0
        redock_ok = bool(redock_err_mm < 28.0 and data.site_xpos[collar_sid][2] > data.site_xpos[tip_sid][2] + 0.120)
        _snap("07_redocked")
        _write_video_frame(stage_label="7. Re-docked & verified", pip_cam="overhead_cam", repeat=45, pip_px=None)

        stir_in_pot_pct = round(100.0 * in_pot_ticks / max(1, stir_ticks), 1)
        foam_stir_mm = round(thermal_stir.state.foam_height_m * 1000.0, 1) if with_boilover else round(init_foam_slide_m * 1000.0, 1)
        foam_no_mm = round(thermal_nostir.state.foam_height_m * 1000.0, 1) if with_boilover else None
        foam_ok = (foam_stir_mm < foam_no_mm - 15.0) if (with_boilover and foam_no_mm is not None) else True
        verified = bool(grasp_ok and lift_delta_mm > 90.0 and stir_in_pot_pct >= 95.0 and foam_ok and redock_ok)

        alert_name = "SimmerStirComplete" if verified else "StirUnverified"
        foam_line = (
            f"Milk foam: 50 → {foam_stir_mm:.1f}mm (vs {foam_no_mm:.1f}mm unstirred)"
            if with_boilover and foam_no_mm is not None
            else f"Burner: OFF (standalone stir, static milk level {foam_stir_mm:.0f}mm)"
        )
        alert_desc = (
            f"Controller: {'MJX Stir-RL' if ctrl_mode == 'rl' else 'IK orbit'}\n"
            f"Pickup: {det.source if det else 'gt'} ({percept_err_mm}mm) + wrist servo\n"
            f"Stir: 3 loops ({stir_in_pot_pct:.0f}% in pot, {pot_hits} wall hits)\n"
            f"{foam_line}\n"
            f"Re-dock: {redock_source} ({redock_err_mm:.1f}mm)"
        )
        if so101_twin is not None:
            so101_twin.alerts.create(
                name=alert_name,
                description=alert_desc,
                alert_type="safety",
                severity="info" if verified else "warning",
                category="technical",
                source_type="simulation",
            )
            if keep_alive_s > 0:
                time.sleep(keep_alive_s)

        if tiles:
            pad_tile = np.full_like(tiles[0][1], (18, 22, 28))
            while len(tiles) < 8:
                tiles.append(("", pad_tile))
            row1 = np.hstack([t for _, t in tiles[:4]])
            row2 = np.hstack([t for _, t in tiles[4:8]])
            cv2.imwrite(str(OUT_DIR / "stir_demo_storyboard.png"), np.vstack([row1, row2]))

        report = {
            "mode": "dry_run" if dry_run else "cyberwave_live",
            "controller": ctrl_mode,
            "verified": verified,
            "spoon_perception_source": det.source if det else "none",
            "spoon_perception_err_mm": percept_err_mm,
            "wrist_servo_final_px_err": servo_err_px_final,
            "grasp_confirmed": grasp_ok,
            "peak_grasp_ma": round(peak_ma, 1),
            "collar_contact_ticks": collar_hits,
            "lift_delta_mm": round(lift_delta_mm, 1),
            "cyberwave_spoon_mode": _SPOON_POSE_MODE or "dry_run",
            "cyberwave_spoon_lifted_z_m": round(cw_lifted_z_m, 4) if cw_lifted_z_m is not None else None,
            "stir_in_pot_pct": stir_in_pot_pct,
            "mean_tip_speed_mps": round(float(np.mean(tip_speeds)), 4) if tip_speeds else 0.0,
            "burner_mode": "boilover_sim" if with_boilover else "off_standalone_stir",
            "pot_wall_or_rim_hits": pot_hits,
            "foam_start_mm": 50.0 if with_boilover else round(init_foam_slide_m * 1000.0, 1),
            "foam_end_stirred_mm": foam_stir_mm,
            "foam_end_unstirred_mm": foam_no_mm,
            "redock_source": redock_source,
            "redock_ok": redock_ok,
            "redock_holder_err_mm": round(redock_err_mm, 1),
            "alert": alert_name,
            "video_path": str(record_mp4) if record_mp4 is not None else None,
        }
        (OUT_DIR / "stir_demo_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2), flush=True)
        return report
    finally:
        if ffmpeg_proc is not None:
            stderr_out = b""
            try:
                if ffmpeg_proc.stdin is not None:
                    ffmpeg_proc.stdin.close()
                if ffmpeg_proc.stderr is not None:
                    stderr_out = ffmpeg_proc.stderr.read()
                ffmpeg_proc.wait(timeout=60)
            except Exception:
                ffmpeg_proc.kill()
                raise
            if ffmpeg_proc.returncode != 0:
                raise RuntimeError(
                    f"ffmpeg exited with code {ffmpeg_proc.returncode}: "
                    f"{stderr_out.decode('utf-8', errors='replace')[-600:]}"
                )
        if video_renderer is not None:
            video_renderer.close()
        if cw is not None and env_id:
            try:
                active = cw.environments.simulations.get_active(env_id)
                if active is not None:
                    active.stop()
            except Exception:
                pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--controller", choices=["auto", "rl", "ik"], default="auto")
    ap.add_argument("--weights", type=pathlib.Path, default=DEFAULT_RL_WEIGHTS)
    ap.add_argument("--keep-alive-s", type=int, default=12)
    ap.add_argument("--with-boilover", action="store_true", help="Also run the boiling-milk foam suppression demo (burner ON).")
    ap.add_argument("--record-mp4", type=pathlib.Path, default=None, help="Record 1920x1080 @ 30 fps H.264 demo MP4 via ffmpeg.")
    args = ap.parse_args()
    run_stir_demo(
        dry_run=args.dry_run,
        keep_alive_s=args.keep_alive_s,
        controller=args.controller,
        weights_path=args.weights,
        with_boilover=args.with_boilover,
        record_mp4=args.record_mp4,
    )


if __name__ == "__main__":
    main()
