"""Honest 120-episode unseen-geometry / unseen-position eval for RL v3d (ZERO masking).

Audits EVERY raw non-knob contact from MuJoCo `data.contact` (NO masking of
jaw<->stove_front!). Tests BOTH interpolation and extrapolation beyond v3d training:
- Training knob widths: [8, 11, 14] mm
- Eval unseen widths:   [7.0, 9.5, 12.5, 15.5] mm (30 eps each = 120 eps!)
- Stove XY shift: ±1.8 cm (wider than ±1.5 cm training!)
- Arm jitter: ±5° on joints 1–5
- Knob start: 45°–90°
- Knob damping: 0.06–0.26, frictionloss: 0.005–0.028
- Servo lag: EMA alpha = 0.80
- Knob-angle obs noise: ±3°, general obs noise: N(0, 0.015)
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib

import mujoco
import numpy as np


class LocalContactRLv3dPolicy:
    """Pure-NumPy inference wrapper for knob-local Contact-RL v3d (15-D obs, prev_ctrl residual)."""

    def __init__(self, weights_path: pathlib.Path) -> None:
        w = np.load(weights_path)
        self.w0 = w["w0"].astype(np.float32)
        self.b0 = w["b0"].astype(np.float32)
        self.w2 = w["w2"].astype(np.float32)
        self.b2 = w["b2"].astype(np.float32)
        self.w4 = w["w4"].astype(np.float32)
        self.b4 = w["b4"].astype(np.float32)
        self.obs_dim = int(w["obs_dim"])
        self.align_offset = w["align_offset"].astype(np.float32)
        self.max_step_deg = w["max_step_deg"].astype(np.float32)
        self.pre_grasp_q_deg = w["pre_grasp_q_deg"].astype(np.float32)
        self.q_low = np.array([-110.0, -100.0, -100.0, -95.0, -160.0, -10.0], dtype=np.float32)
        self.q_high = np.array([110.0, 100.0, 90.0, 95.0, 160.0, 100.0], dtype=np.float32)

    @staticmethod
    def _elu(x: np.ndarray) -> np.ndarray:
        return np.where(x > 0.0, x, np.exp(np.clip(x, -20.0, 0.0)) - 1.0)

    def build_obs(
        self,
        q_deg: np.ndarray,
        ee_pos: np.ndarray,
        fin_xyz: np.ndarray,
        knob_rad_est: float,
        torque_nm: float,
        qa_deg: float,
        qc_deg: float,
    ) -> np.ndarray:
        ee_local = (ee_pos - (fin_xyz + self.align_offset)) * 10.0
        wroll_rad = math.radians(float(q_deg[4]))
        torque_norm = abs(torque_nm) / 3.35
        stall_norm = max(0.0, qa_deg - qc_deg) / 15.0
        return np.concatenate([
            ee_local.astype(np.float32),
            np.array([math.sin(wroll_rad), math.cos(wroll_rad)], dtype=np.float32),
            np.array([math.sin(knob_rad_est), math.cos(knob_rad_est)], dtype=np.float32),
            (q_deg / 90.0).astype(np.float32),
            np.array([torque_norm, stall_norm], dtype=np.float32),
        ], axis=0)

    def predict_cmd_deg(self, prev_target_deg: np.ndarray, obs: np.ndarray) -> np.ndarray:
        h = self._elu(obs @ self.w0.T + self.b0)
        h = self._elu(h @ self.w2.T + self.b2)
        act_t = np.tanh(h @ self.w4.T + self.b4)
        return np.clip(prev_target_deg + act_t * self.max_step_deg, self.q_low, self.q_high).astype(np.float32)


def evaluate(
    weights_path: pathlib.Path,
    xml_path: pathlib.Path = pathlib.Path("assets/kitchen_station/mjcf/sousarm_mjx_rl.xml"),
    n_episodes: int = 120,
    out_path: pathlib.Path = pathlib.Path("eval_contact_rl_v3d_honest_report.json"),
    max_steps: int = 90,
    seed: int = 2029,
) -> dict:
    policy = LocalContactRLv3dPolicy(weights_path)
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

    # Strictly unseen widths (both interpolated AND extrapolated outside [8, 11, 14] mm!)
    unseen_half_y = [0.0035, 0.00475, 0.00625, 0.00775]
    rng = np.random.default_rng(seed)
    results = []
    bad_pair_counts: dict[str, int] = {}

    for ep in range(n_episodes):
        dx = float(rng.uniform(-0.018, 0.018))
        dy = float(rng.uniform(-0.018, 0.018))
        q_jit = rng.uniform(-5.0, 5.0, size=5).astype(np.float32)
        init_knob_deg = float(rng.uniform(45.0, 90.0))
        half_y = unseen_half_y[ep % len(unseen_half_y)]
        damping = float(rng.uniform(0.06, 0.26))
        floss = float(rng.uniform(0.005, 0.028))
        ema_alpha = 0.80

        model.body_pos[stove_bid, 0] = base_stove_xy[0] + dx
        model.body_pos[stove_bid, 1] = base_stove_xy[1] + dy
        model.geom_size[kf_gid, 1] = half_y
        model.dof_damping[knob_dof] = damping
        model.dof_frictionloss[knob_dof] = floss

        mujoco.mj_resetData(model, data)
        q_deg = policy.pre_grasp_q_deg.copy()
        q_deg[:5] += q_jit
        data.qpos[:6] = np.radians(q_deg)
        data.qpos[knob_qadr] = math.radians(init_knob_deg)
        prev_ctrl = np.radians(q_deg).astype(np.float32)
        data.ctrl[:6] = prev_ctrl
        mujoco.mj_forward(model, data)

        fin_xyz = data.site_xpos[fin_sid].copy().astype(np.float32)
        ep_bad = 0
        ep_grasp_ma: list[float] = []
        time_to_off_s: float | None = None

        for step in range(max_steps):
            cur_deg = np.degrees(data.qpos[:6]).astype(np.float32)
            ee_pos = data.site_xpos[gripper_sid].copy().astype(np.float32)
            knob_rad_est = float(data.qpos[knob_qadr]) + float(rng.normal(0.0, math.radians(3.0)))
            torque_nm = float(data.actuator_force[5])
            qa_deg = math.degrees(float(data.qpos[5]))
            qc_deg = math.degrees(float(data.ctrl[5]))

            obs = policy.build_obs(cur_deg, ee_pos, fin_xyz, knob_rad_est, torque_nm, qa_deg, qc_deg)
            obs = obs + rng.normal(0.0, 0.015, size=obs.shape).astype(np.float32)
            prev_target_deg = np.degrees(prev_ctrl).astype(np.float32)
            target_rad = np.radians(policy.predict_cmd_deg(prev_target_deg, obs)).astype(np.float32)
            ctrl_rad = ema_alpha * target_rad + (1.0 - ema_alpha) * prev_ctrl
            prev_ctrl = ctrl_rad
            data.ctrl[:6] = ctrl_rad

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
            if has_intended and stall > 1.8:
                ep_grasp_ma.append(abs(float(data.actuator_force[5])) / 3.35 * 1500.0)

            k_deg = math.degrees(float(data.qpos[knob_qadr]))
            if k_deg <= 5.0 and time_to_off_s is None:
                time_to_off_s = (step + 1) * 0.08

        final_knob = math.degrees(float(data.qpos[knob_qadr]))
        ok = bool(final_knob <= 5.0)
        ok_clean = bool(ok and ep_bad == 0)
        results.append({
            "episode": ep,
            "knob_width_mm": round(half_y * 2000.0, 1),
            "success_le5": ok,
            "success_zero_col": ok_clean,
            "non_knob_contacts": ep_bad,
            "init_knob_deg": round(init_knob_deg, 1),
            "final_knob_deg": round(final_knob, 2),
            "mean_grasp_ma": round(float(np.mean(ep_grasp_ma)), 1) if ep_grasp_ma else 0.0,
            "time_to_off_s": round(time_to_off_s, 2) if time_to_off_s is not None else None,
        })

    succ = sum(1 for r in results if r["success_le5"])
    clean = sum(1 for r in results if r["non_knob_contacts"] == 0)
    both = sum(1 for r in results if r["success_zero_col"])
    mas = [r["mean_grasp_ma"] for r in results if r["mean_grasp_ma"] > 0]
    times = [r["time_to_off_s"] for r in results if r["time_to_off_s"] is not None]

    by_width: dict[str, dict] = {}
    for hy in unseen_half_y:
        w_mm = f"{hy * 2000.0:.1f}mm"
        sub = [r for r in results if abs(r["knob_width_mm"] - hy * 2000.0) < 0.2]
        by_width[w_mm] = {
            "n": len(sub),
            "success_le5_pct": round(100.0 * sum(1 for r in sub if r["success_le5"]) / max(1, len(sub)), 1),
            "zero_col_pct": round(100.0 * sum(1 for r in sub if r["non_knob_contacts"] == 0) / max(1, len(sub)), 1),
            "both_pct": round(100.0 * sum(1 for r in sub if r["success_zero_col"]) / max(1, len(sub)), 1),
        }

    summary = {
        "weights": str(weights_path),
        "episodes": n_episodes,
        "randomization": (
            "unseen knob_widths=[7.0,9.5,12.5,15.5]mm, stove_xy=±1.8cm, arm_jitter=±5°, "
            "knob_init=45°–90°, damping=0.06–0.26, frictionloss=0.005–0.028, ema_alpha=0.80, "
            "knob_angle_noise=±3°, obs_noise=0.015"
        ),
        "success_le5_count": succ,
        "success_le5_pct": round(100.0 * succ / n_episodes, 1),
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
        "by_unseen_knob_width": by_width,
        "top_bad_contact_pairs": bad_pair_counts,
    }
    out_path.write_text(json.dumps({**summary, "results": results}, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=pathlib.Path, default=pathlib.Path("sousarm_knob_contact_rl_v3d_weights.npz"))
    ap.add_argument("--episodes", type=int, default=120)
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("eval_contact_rl_v3d_honest_report.json"))
    args = ap.parse_args()
    evaluate(args.weights, n_episodes=args.episodes, out_path=args.out)
