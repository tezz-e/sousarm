"""Pure-physics MuJoCo validation of the full SousArm101 upright-spoon pickup & stirring flow.

No welding cheat! The 85 g wooden spoon has a real `<freejoint/>` inside a hollow ceramic
cup, and the hollow cooking pot has 12 solid wall segments. Renders a storyboard PNG to
`artifacts/stir/stir_physics_storyboard.png` and prints telemetry JSON.
"""

from __future__ import annotations

import json
import math
import pathlib
from dataclasses import replace

import cv2
import mujoco
import numpy as np

from sousarm.config import SousArmConfig
from sousarm.control.grasp_monitor import GraspContactDetector
from sousarm.control.ik_solver import SO101IKSolver
from sousarm.control.stir_controller import (
    DEFAULT_POT_XY,
    DEFAULT_POT_RIM_Z,
    build_stir_orbit_waypoints,
    check_spoon_tip_in_pot,
    compute_pot_stir_waypoint,
    compute_spoon_stand_poses,
)
from sousarm.sim.thermal_model import ThermalFoamModel

SCENE_XML = pathlib.Path("assets/kitchen_station/mjcf/sousarm_stir_scene.xml")
OUT_DIR = pathlib.Path("artifacts/stir")
ORDER = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def _solve_pose(ik: SO101IKSolver, xyz, axis, wroll_deg: float, grip_deg: float, q_init=None) -> tuple[np.ndarray, np.ndarray]:
    r = ik.solve(
        xyz, axis, q_init=q_init, wrist_roll_rad=math.radians(wroll_deg),
        damping=0.015, axis_weight=0.14, pos_tol=0.006, axis_tol=0.22,
        max_iters=300, restarts=6,
    )
    arr = np.array([r.joints_deg[k] for k in ORDER[:5]] + [grip_deg], dtype=np.float64)
    return arr, r.joints_rad


def _step_to(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    target_deg: np.ndarray,
    steps: int,
    substeps: int,
    thermal: ThermalFoamModel | None = None,
    foam_act_id: int = -1,
    tip_sid: int = -1,
    prev_tip: np.ndarray | None = None,
    on_sample=None,
) -> np.ndarray:
    start_rad = data.ctrl[:6].copy()
    end_rad = np.radians(target_deg)
    dt_step = substeps * model.opt.timestep
    for s in range(1, steps + 1):
        a = s / float(steps)
        ease = a * a * (3.0 - 2.0 * a)
        data.ctrl[:6] = start_rad + ease * (end_rad - start_rad)
        for _ in range(substeps):
            mujoco.mj_step(model, data)
        if thermal is not None and tip_sid >= 0:
            cur_tip = data.site_xpos[tip_sid].copy()
            in_pot = check_spoon_tip_in_pot(cur_tip)
            v_tip = float(np.linalg.norm(cur_tip - prev_tip) / max(dt_step, 1e-6)) if (prev_tip is not None and in_pot) else 0.0
            prev_tip = cur_tip
            h = thermal.step(dt=dt_step, knob_normalized=1.0, stir_tip_speed_mps=v_tip)
            if foam_act_id >= 0:
                data.ctrl[foam_act_id] = max(0.0, min(0.055, h - thermal.cfg.h_min))
            if on_sample is not None:
                on_sample(cur_tip, in_pot, v_tip, h)
        elif on_sample is not None:
            on_sample(data.site_xpos[tip_sid].copy() if tip_sid >= 0 else None, False, 0.0, 0.0)
    return prev_tip


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = SousArmConfig()
    simmer_cfg = replace(cfg.thermal, k_heat=0.0052, k_dissipate=0.0018, k_stir=0.090)
    thermal_stir = ThermalFoamModel(simmer_cfg)
    thermal_nostir = ThermalFoamModel(simmer_cfg)
    thermal_stir.reset(initial_height_m=0.050, knob_normalized=1.0)
    thermal_nostir.reset(initial_height_m=0.050, knob_normalized=1.0)

    model = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    data = mujoco.MjData(model)
    ik = SO101IKSolver()

    collar_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "spoon_collar_site")
    tip_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "spoon_tip_site")
    grip_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "gripper")
    foam_act_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "foam_height_act")
    fj_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "fixed_jaw_pad")
    mj_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "moving_jaw_pad")
    collar_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "spoon_collar_col")
    shaft_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "spoon_shaft_col")
    bowl_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "spoon_bowl_col")
    pot_geoms = {i for i in range(model.ngeom) if "pot_" in str(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i))}

    # Start arm well clear so it does NOT visually occlude the spoon at t=0
    q_ready = np.array([20.0, -55.0, 50.0, 15.0, 90.0, 68.0], dtype=np.float64)
    data.qpos[:6] = np.radians(q_ready)
    data.ctrl[:6] = np.radians(q_ready)
    data.ctrl[foam_act_id] = 0.030
    for _ in range(800):
        mujoco.mj_step(model, data)

    # Read settled spoon collar position (from physics equilibrium, then detect via perception later)
    collar_xyz = tuple(float(v) for v in data.site_xpos[collar_sid])
    stand_init_tip_z = float(data.site_xpos[tip_sid][2])
    print(f"Settled spoon collar={np.round(collar_xyz, 4)}, tip_z={stand_init_tip_z:.4f}")

    renderer = mujoco.Renderer(model, height=480, width=640)
    opt = mujoco.MjvOption()
    opt.geomgroup[2] = 1
    opt.geomgroup[3] = 0
    tiles: list[tuple[str, np.ndarray]] = []

    def _snap(label: str) -> None:
        renderer.update_scene(data, camera="external_cam", scene_option=opt)
        bgr = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(OUT_DIR / f"{label}.png"), bgr)
        t = cv2.resize(bgr, (320, 240))
        cv2.rectangle(t, (0, 0), (320, 24), (18, 22, 28), -1)
        cv2.putText(t, label, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 245, 250), 1, cv2.LINE_AA)
        tiles.append((label, t))

    _snap("01_ready")

    poses = compute_spoon_stand_poses(collar_xyz, pre_standoff_m=0.060, lift_height_m=0.145)
    q_pre, r_pre = _solve_pose(ik, poses["pre_grasp"].gripper_xyz, poses["pre_grasp"].approach_axis, poses["pre_grasp"].wrist_roll_deg, 68.0)
    q_grasp, r_gr = _solve_pose(ik, poses["grasp"].gripper_xyz, poses["grasp"].approach_axis, poses["grasp"].wrist_roll_deg, 68.0, q_init=r_pre)
    q_clamp = q_grasp.copy()
    q_clamp[5] = 3.0  # Snug pinch (~7mm gap on 11mm flanged silicone collar -> zero wedge pop-out!)
    q_lift, r_li = _solve_pose(ik, poses["lift"].gripper_xyz, poses["lift"].approach_axis, poses["lift"].wrist_roll_deg, 3.0, q_init=r_gr)

    # Transit above pot rim tilted 38°, then descend into orbit (exact verified sweet spot!)
    w0 = compute_pot_stir_waypoint(0.0, pot_xy=(0.240, 0.095), orbit_r_m=0.022, tip_z_m=0.172, tilt_deg=38.0)
    q_above_pot, r_ab = _solve_pose(
        ik,
        (w0.gripper_xyz[0], w0.gripper_xyz[1], w0.gripper_xyz[2] + 0.095),
        w0.approach_axis, w0.wrist_roll_deg, 3.0, q_init=r_li,
    )
    q_stir_start, r_st = _solve_pose(ik, w0.gripper_xyz, w0.approach_axis, w0.wrist_roll_deg, 3.0, q_init=r_ab)

    orbit = build_stir_orbit_waypoints(n_per_loop=16, pot_xy=(0.240, 0.095), orbit_r_m=0.022, tip_z_m=0.172, tilt_deg=38.0)
    orbit_qs = []
    prev_r = r_st
    for wp in orbit:
        qi, prev_r = _solve_pose(ik, wp.gripper_xyz, wp.approach_axis, wp.wrist_roll_deg, 3.0, q_init=prev_r)
        orbit_qs.append(qi)

    substeps = 10  # 0.02s per control tick
    grasp_det = GraspContactDetector(torque_thresh_nm=0.40, stall_deg_thresh=2.0, debounce_steps=2)
    peak_ma = 0.0
    grasp_ok = False
    spoon_contacts = 0

    def _audit_grasp(*_args):
        nonlocal peak_ma, grasp_ok, spoon_contacts
        gr = grasp_det.update(float(data.actuator_force[5]), math.degrees(float(data.qpos[5])), math.degrees(float(data.ctrl[5])))
        peak_ma = max(peak_ma, gr.est_current_ma)
        if gr.grasp_confirmed:
            grasp_ok = True
        for ci in range(data.ncon):
            p = {data.contact[ci].geom1, data.contact[ci].geom2}
            if collar_gid in p and (fj_gid in p or mj_gid in p):
                spoon_contacts += 1

    _step_to(model, data, q_pre, steps=35, substeps=substeps)
    _step_to(model, data, q_grasp, steps=30, substeps=substeps)
    _snap("02_approach")
    _step_to(model, data, q_clamp, steps=30, substeps=substeps, on_sample=_audit_grasp)
    _snap("03_clamp")
    print(f"After clamp: grip_err={(np.linalg.norm(data.site_xpos[grip_sid]-data.site_xpos[collar_sid]))*1000:.1f}mm, peak_ma={peak_ma:.1f}, grasp_ok={grasp_ok}, collar_contacts={spoon_contacts}")

    # Lift straight out of ceramic holder!
    _step_to(model, data, q_lift, steps=45, substeps=substeps)
    lifted_tip_z = float(data.site_xpos[tip_sid][2])
    lift_delta_mm = (lifted_tip_z - stand_init_tip_z) * 1000.0
    grip_slip_mm = float(np.linalg.norm(data.site_xpos[grip_sid] - data.site_xpos[collar_sid])) * 1000.0
    print(f"After lift: tip_z={lifted_tip_z:.4f} (delta={lift_delta_mm:+.1f}mm), grip-to-collar={grip_slip_mm:.1f}mm")
    _snap("04_lift")

    # Transit above pot & lower into milk
    _step_to(model, data, q_above_pot, steps=50, substeps=substeps)
    _snap("05_above_pot")
    prev_tip = _step_to(model, data, q_stir_start, steps=40, substeps=substeps, tip_sid=tip_sid)

    # Stir 3 full circular loops!
    pot_wall_hits = 0
    in_pot_ticks = 0
    total_stir_ticks = 0
    tip_speeds: list[float] = []

    def _audit_stir(tip, in_pot, v_tip, h_stir):
        nonlocal pot_wall_hits, in_pot_ticks, total_stir_ticks
        total_stir_ticks += 1
        if in_pot:
            in_pot_ticks += 1
            tip_speeds.append(v_tip)
        thermal_nostir.step(dt=substeps * model.opt.timestep, knob_normalized=1.0, stir_tip_speed_mps=0.0)
        for ci in range(data.ncon):
            c = data.contact[ci]
            if c.dist >= 0.001:
                continue
            p = {c.geom1, c.geom2}
            if (p & pot_geoms) and (p & {bowl_gid, shaft_gid, collar_gid, fj_gid, mj_gid}):
                pot_wall_hits += 1

    for loop_idx in range(3):
        for wi, qi in enumerate(orbit_qs):
            prev_tip = _step_to(
                model, data, qi, steps=8, substeps=substeps,
                thermal=thermal_stir, foam_act_id=foam_act_id,
                tip_sid=tip_sid, prev_tip=prev_tip, on_sample=_audit_stir,
            )
            if loop_idx == 1 and wi == 8:
                _snap("06_stirring")

    post_stir_slip_mm = float(np.linalg.norm(data.site_xpos[grip_sid] - data.site_xpos[collar_sid])) * 1000.0
    # Lift cleanly out of pot -> return to exact upright lift pose q_lift (zero branch flip!) -> lower into cup -> release!
    _step_to(model, data, q_above_pot, steps=45, substeps=substeps)
    dock_poses = compute_spoon_stand_poses((0.020, -0.085, 0.228), pre_standoff_m=0.060, lift_height_m=0.130)
    q_dock_probe, r_dp = _solve_pose(ik, dock_poses["lift"].gripper_xyz, dock_poses["lift"].approach_axis, dock_poses["lift"].wrist_roll_deg, 3.0, q_init=r_li)
    _step_to(model, data, q_dock_probe, steps=60, substeps=substeps)
    tip_err_xy = data.site_xpos[tip_sid][:2] - np.array([0.020, -0.085])
    # Only apply small tip offset correction (avoid runaway if spoon dropped in pot)
    tip_err_xy = np.clip(tip_err_xy, -0.045, 0.045)
    corr_xy = (0.020 - float(tip_err_xy[0]), -0.085 - float(tip_err_xy[1]))
    dock_corr = compute_spoon_stand_poses((corr_xy[0], corr_xy[1], 0.228), pre_standoff_m=0.060, lift_height_m=0.130)
    q_dock_above, r_da = _solve_pose(ik, dock_corr["lift"].gripper_xyz, dock_corr["lift"].approach_axis, dock_corr["lift"].wrist_roll_deg, 3.0, q_init=r_dp)
    q_dock_lower, r_dl = _solve_pose(ik, dock_corr["grasp"].gripper_xyz, dock_corr["grasp"].approach_axis, dock_corr["grasp"].wrist_roll_deg, 3.0, q_init=r_da)
    q_dock_open = q_dock_lower.copy()
    q_dock_open[5] = 68.0
    q_dock_back, _ = _solve_pose(ik, dock_corr["pre_grasp"].gripper_xyz, dock_corr["pre_grasp"].approach_axis, dock_corr["pre_grasp"].wrist_roll_deg, 68.0, q_init=r_dl)
    _step_to(model, data, q_dock_above, steps=25, substeps=substeps)
    _step_to(model, data, q_dock_lower, steps=45, substeps=substeps)
    _step_to(model, data, q_dock_open, steps=25, substeps=substeps)
    _step_to(model, data, q_dock_back, steps=30, substeps=substeps)
    # Settle 0.6s after release so we verify the spoon truly stays standing in the holder!
    for _ in range(300):
        mujoco.mj_step(model, data)
    redock_tip = data.site_xpos[tip_sid].copy()
    redock_collar = data.site_xpos[collar_sid].copy()
    redock_dist_mm = math.hypot(redock_tip[0] - 0.020, redock_tip[1] - (-0.085)) * 1000.0
    redock_ok = bool(redock_dist_mm < 28.0 and redock_collar[2] > redock_tip[2] + 0.120)
    _snap("07_redocked")

    summary = {
        "grasp_confirmed": grasp_ok,
        "peak_grasp_ma": round(peak_ma, 1),
        "collar_contact_ticks": spoon_contacts,
        "lift_delta_mm": round(lift_delta_mm, 1),
        "post_lift_slip_mm": round(grip_slip_mm, 1),
        "post_stir_slip_mm": round(post_stir_slip_mm, 1),
        "stir_in_pot_pct": round(100.0 * in_pot_ticks / max(1, total_stir_ticks), 1),
        "mean_tip_speed_mps": round(float(np.mean(tip_speeds)), 4) if tip_speeds else 0.0,
        "pot_wall_or_rim_hits": pot_wall_hits,
        "redock_ok": redock_ok,
        "redock_holder_err_mm": round(redock_dist_mm, 1),
        "foam_start_mm": 50.0,
        "foam_end_stirred_mm": round(thermal_stir.state.foam_height_m * 1000.0, 1),
        "foam_end_unstirred_mm": round(thermal_nostir.state.foam_height_m * 1000.0, 1),
    }
    print(json.dumps(summary, indent=2))
    (OUT_DIR / "stir_physics_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if tiles:
        row1 = np.hstack([t for _, t in tiles[:3]])
        row2 = np.hstack([t for _, t in tiles[3:6]])
        cv2.imwrite(str(OUT_DIR / "stir_physics_storyboard.png"), np.vstack([row1, row2]))
        if len(tiles) >= 7:
            pad_tile = np.full_like(tiles[0][1], (18, 22, 28))
            row3 = np.hstack([tiles[6][1], pad_tile, pad_tile])
            cv2.imwrite(str(OUT_DIR / "stir_physics_storyboard_full.png"), np.vstack([row1, row2, row3]))
        print("Saved storyboard:", OUT_DIR / "stir_physics_storyboard.png")


if __name__ == "__main__":
    main()
