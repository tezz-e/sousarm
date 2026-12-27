"""Honest 100-episode pure-contact CPU MuJoCo eval with REAL solid-collision auditing.

Matches items #3 & #4 of fix_plan.md:
- Solid primitive collisions on countertop, stove_col, pot_col, upper/lower arm,
  wrist, and wrist_cam_col housing.
- Counts EVERY non-knob contact from MuJoCo's `data.contact` buffer.
- Harder randomization: start arm jitter ±6°, stove XY ±2 cm, knob start 45°–90°,
  knob damping 0.08–0.22, obs noise N(0, 0.015).
- Reports honest success rate, zero-collision %, current mA spread, and time-to-off.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

import mujoco
import numpy as np

_SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from eval_dgpo_pure_contact import ContactRLPolicy  # noqa: E402


def evaluate(
    weights_path: pathlib.Path,
    xml_path: pathlib.Path = pathlib.Path("assets/kitchen_station/mjcf/sousarm_mjx_rl.xml"),
    n_episodes: int = 100,
    max_steps: int = 90,
    seed: int = 2026,
) -> dict:
    policy = ContactRLPolicy(weights_path)
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)

    gripper_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "gripper")
    fin_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "knob_fin_center")
    knob_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "stove_knob_joint")
    knob_qadr = int(model.jnt_qposadr[knob_jnt])
    knob_dof = int(model.jnt_dofadr[knob_jnt])
    stove_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "stove_chassis")
    base_stove_xy = model.body_pos[stove_bid, :2].copy()

    kf_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "knob_fin_col")
    fj_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "fixed_jaw_pad")
    mj_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "moving_jaw_pad")

    rng = np.random.default_rng(seed)
    results = []
    bad_pair_counts: dict[str, int] = {}

    for ep in range(n_episodes):
        dx = float(rng.uniform(-0.020, 0.020))
        dy = float(rng.uniform(-0.020, 0.020))
        q_jit = rng.uniform(-6.0, 6.0, size=5).astype(np.float32)
        init_knob_deg = float(rng.uniform(45.0, 90.0))
        damping = float(rng.uniform(0.08, 0.22))

        model.body_pos[stove_bid, 0] = base_stove_xy[0] + dx
        model.body_pos[stove_bid, 1] = base_stove_xy[1] + dy
        model.dof_damping[knob_dof] = damping

        mujoco.mj_resetData(model, data)
        q_deg = policy.pre_grasp_q_deg.copy()
        q_deg[:5] += q_jit
        data.qpos[:6] = np.radians(q_deg)
        data.qpos[knob_qadr] = math.radians(init_knob_deg)
        data.ctrl[:6] = np.radians(q_deg)
        mujoco.mj_forward(model, data)

        fin_xyz = data.site_xpos[fin_sid].copy().astype(np.float32)
        ep_bad = 0
        ep_grasp_ma: list[float] = []
        time_to_off_s: float | None = None

        for step in range(max_steps):
            cur_deg = np.degrees(data.qpos[:6]).astype(np.float32)
            ee_pos = data.site_xpos[gripper_sid].copy().astype(np.float32)
            torque_nm = float(data.actuator_force[5])
            qa_deg = math.degrees(float(data.qpos[5]))
            qc_deg = math.degrees(float(data.ctrl[5]))

            obs = policy.build_obs(cur_deg, ee_pos, fin_xyz, torque_nm, qa_deg, qc_deg)
            obs = obs + rng.normal(0.0, 0.015, size=obs.shape).astype(np.float32)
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
                    ep_bad += 1
                    n1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, c.geom1)
                    n2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, c.geom2)
                    key = " <-> ".join(sorted([str(n1), str(n2)]))
                    bad_pair_counts[key] = bad_pair_counts.get(key, 0) + 1

            stall = max(0.0, math.degrees(float(data.qpos[5] - data.ctrl[5])))
            if has_intended and stall > 2.0:
                ep_grasp_ma.append(abs(float(data.actuator_force[5])) / 3.35 * 1500.0)

            k_deg = math.degrees(float(data.qpos[knob_qadr]))
            if k_deg < 5.0 and time_to_off_s is None:
                time_to_off_s = (step + 1) * 0.08

        final_knob = math.degrees(float(data.qpos[knob_qadr]))
        ok = bool(final_knob < 10.0)
        ok_clean = bool(ok and ep_bad == 0)
        results.append({
            "episode": ep,
            "success": ok,
            "success_zero_col": ok_clean,
            "non_knob_contacts": ep_bad,
            "init_knob_deg": round(init_knob_deg, 1),
            "final_knob_deg": round(final_knob, 2),
            "mean_grasp_ma": round(float(np.mean(ep_grasp_ma)), 1) if ep_grasp_ma else 0.0,
            "time_to_off_s": round(time_to_off_s, 2) if time_to_off_s is not None else None,
        })

    succ = sum(1 for r in results if r["success"])
    clean = sum(1 for r in results if r["non_knob_contacts"] == 0)
    both = sum(1 for r in results if r["success_zero_col"])
    mas = [r["mean_grasp_ma"] for r in results if r["mean_grasp_ma"] > 0]
    times = [r["time_to_off_s"] for r in results if r["time_to_off_s"] is not None]

    summary = {
        "weights": str(weights_path),
        "episodes": n_episodes,
        "randomization": "arm_jitter=±6°, stove_xy=±2cm, knob_init=45°–90°, damping=0.08–0.22, obs_noise=0.015",
        "success_count": succ,
        "success_rate_pct": round(100.0 * succ / n_episodes, 1),
        "zero_collision_episodes": clean,
        "zero_collision_pct": round(100.0 * clean / n_episodes, 1),
        "success_and_zero_collision_count": both,
        "success_and_zero_collision_pct": round(100.0 * both / n_episodes, 1),
        "mean_final_knob_deg": round(float(np.mean([r["final_knob_deg"] for r in results])), 2),
        "median_final_knob_deg": round(float(np.median([r["final_knob_deg"] for r in results])), 2),
        "grasp_current_ma_min": round(float(np.min(mas)), 1) if mas else 0.0,
        "grasp_current_ma_median": round(float(np.median(mas)), 1) if mas else 0.0,
        "grasp_current_ma_max": round(float(np.max(mas)), 1) if mas else 0.0,
        "mean_time_to_off_s": round(float(np.mean(times)), 2) if times else None,
        "top_bad_contact_pairs": bad_pair_counts,
    }
    out = pathlib.Path("eval_contact_rl_v2_honest_report.json")
    out.write_text(json.dumps({**summary, "results": results}, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=pathlib.Path, default=pathlib.Path("sousarm_knob_contact_rl_v2_weights.npz"))
    ap.add_argument("--episodes", type=int, default=100)
    args = ap.parse_args()
    evaluate(args.weights, n_episodes=args.episodes)
