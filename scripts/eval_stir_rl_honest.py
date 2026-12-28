"""Honest 100-episode unseen-perturbation evaluator: Residual Stirring RL vs Open-Loop IK baseline.

Tests BOTH controllers on the solid 8-wall hollow pot (`sousarm_mjx_stir.xml`) across
perturbations strictly WIDER than training:
- Pot XY shift: ±2.0 cm (training: ±1.6 cm)
- Pot height Z shift: ±0.8 cm (training: ±0.6 cm)
- Held spoon grasp offset inside jaws: ±1.0 cm XYZ (training: ±0.8 cm)
- Arm start jitter: ±5° (training: ±4°)
- Servo lag: EMA alpha in [0.55, 0.95] (training: [0.65, 1.00])
- Command delay: 0 or 1 control step (80 ms)
- Observation noise: N(0, 0.020)

Reports:
- `in_pot_pct`: fraction of timesteps where spoon bowl stays cleanly inside pot
- `zero_hit_episodes_pct`: fraction of full 2-loop episodes with ZERO wall/rim/bottom hits
- `mean_hits_per_ep` & `mean_tracking_err_mm`
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib

import mujoco
import numpy as np

from sousarm.control.stir_rl_policy import StirRLPolicy

XML_PATH = pathlib.Path("assets/kitchen_station/mjcf/sousarm_mjx_stir.xml")


def _rollout(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    policy: StirRLPolicy | None,
    base_orbit_deg: np.ndarray,
    n_episodes: int = 100,
    horizon: int = 64,
    seed: int = 2040,
) -> dict:
    tip_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "spoon_tip_site")
    pot_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pot_body")
    spoon_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "held_spoon")
    base_pot_pos = model.body_pos[pot_bid].copy()
    base_spoon_pos = model.body_pos[spoon_bid].copy()
    n_orbit = int(base_orbit_deg.shape[0])
    orbit_r = 0.022
    target_z_off = 0.052
    inner_r = 0.069

    rng = np.random.default_rng(seed)
    in_pot_all = 0
    total_steps = 0
    zero_hit_eps = 0
    hit_counts = []
    errs_mm = []

    for _ in range(n_episodes):
        dx = float(rng.uniform(-0.020, 0.020))
        dy = float(rng.uniform(-0.020, 0.020))
        dz = float(rng.uniform(-0.008, 0.008))
        s_off = rng.uniform(-0.010, 0.010, size=3)
        ema = float(rng.uniform(0.55, 0.95))
        q_jit = rng.uniform(-5.0, 5.0, size=5)
        delay = int(rng.integers(0, 2))

        pot_pos = base_pot_pos + np.array([dx, dy, dz])
        model.body_pos[pot_bid] = pot_pos
        model.body_pos[spoon_bid] = base_spoon_pos + s_off

        mujoco.mj_resetData(model, data)
        q0_deg = np.clip(base_orbit_deg[0] + q_jit, [-110, -100, -100, -95, -160], [110, 100, 90, 95, 160])
        prev_ctrl = np.radians(q0_deg).astype(np.float32)
        data.qpos[:5] = prev_ctrl
        data.ctrl[:5] = prev_ctrl
        mujoco.mj_forward(model, data)

        q_buf = [prev_ctrl.copy() for _ in range(delay + 1)]
        prev_act = np.zeros(5, dtype=np.float32)
        ep_hits = 0

        for step_idx in range(horizon):
            if policy is not None:
                obs = policy.build_obs(
                    np.degrees(data.qpos[:5]).astype(np.float32),
                    data.site_xpos[tip_sid].astype(np.float32),
                    pot_pos.astype(np.float32),
                    step_idx,
                    prev_act,
                    pot_inner_r=inner_r,
                )
                obs = obs + rng.normal(0.0, 0.020, size=obs.shape).astype(np.float32)
                cmd_deg, prev_act = policy.predict(obs, step_idx)
            else:
                cmd_deg = base_orbit_deg[step_idx % n_orbit]

            target_rad = np.radians(cmd_deg).astype(np.float32)
            prev_ctrl = ema * target_rad + (1.0 - ema) * prev_ctrl
            q_buf.append(prev_ctrl.copy())
            data.ctrl[:5] = q_buf.pop(0)
            for _ in range(20):
                mujoco.mj_step(model, data)

            tip = data.site_xpos[tip_sid]
            phase = (step_idx % n_orbit) * (2.0 * math.pi / n_orbit)
            target_xyz = np.array([
                pot_pos[0] + orbit_r * math.cos(phase),
                pot_pos[1] + orbit_r * math.sin(phase),
                pot_pos[2] + target_z_off,
            ])
            errs_mm.append(float(np.linalg.norm(tip - target_xyz) * 1000.0))
            r_tip = float(np.linalg.norm(tip[:2] - pot_pos[:2]))
            in_pot = (r_tip < inner_r - 0.004) and (pot_pos[2] + 0.012 < tip[2] < pot_pos[2] + 0.088)
            in_pot_all += int(in_pot)
            total_steps += 1
            for ci in range(data.ncon):
                if data.contact[ci].dist < 0.001:
                    ep_hits += 1

        hit_counts.append(ep_hits)
        if ep_hits == 0:
            zero_hit_eps += 1

    model.body_pos[pot_bid] = base_pot_pos
    model.body_pos[spoon_bid] = base_spoon_pos
    return {
        "episodes": n_episodes,
        "in_pot_pct": round(100.0 * in_pot_all / max(1, total_steps), 1),
        "zero_hit_episodes_pct": round(100.0 * zero_hit_eps / n_episodes, 1),
        "mean_hits_per_ep": round(float(np.mean(hit_counts)), 2),
        "mean_tracking_err_mm": round(float(np.mean(errs_mm)), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=pathlib.Path, default=pathlib.Path("sousarm_stir_rl_weights.npz"))
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("eval_stir_rl_honest_report.json"))
    args = ap.parse_args()

    model = mujoco.MjModel.from_xml_path(str(XML_PATH))
    data = mujoco.MjData(model)
    policy = StirRLPolicy(args.weights)

    base_res = _rollout(model, data, None, policy.base_orbit_deg, n_episodes=args.episodes, seed=2040)
    rl_res = _rollout(model, data, policy, policy.base_orbit_deg, n_episodes=args.episodes, seed=2040)
    report = {
        "weights": str(args.weights),
        "randomization": "unseen pot_xy=±2.0cm, pot_z=±0.8cm, spoon_offset=±1.0cm, arm_jitter=±5°, ema=[0.55,0.95], delay=0-1 step, obs_noise=0.020",
        "open_loop_ik_baseline": base_res,
        "residual_stir_rl": rl_res,
    }
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
