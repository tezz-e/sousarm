"""Evaluate the GPU-Parallel MJX Contact-RL policy in 100% PURE-CONTACT CPU MuJoCo.

Loads `assets/kitchen_station/mjcf/sousarm_mjx_rl.xml` — NO `stove_knob_act`,
NO scripted `sim._knob_target_rad` coupling! The passive `stove_knob_joint` can
ONLY rotate when the robot's physical `fixed_jaw_pad` and `moving_jaw_pad`
clamp `knob_fin_col` and apply real contact torque.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib

import mujoco
import numpy as np

from sousarm.control.grasp_monitor import GraspContactDetector

Q_LOW = np.array([-110.0, -100.0, -100.0, -95.0, -160.0, -10.0], dtype=np.float32)
Q_HIGH = np.array([110.0, 100.0, 90.0, 95.0, 160.0, 100.0], dtype=np.float32)


def _elu(x: np.ndarray) -> np.ndarray:
    return np.where(x > 0.0, x, np.expm1(x))


class ContactRLPolicy:
    """Pure-NumPy inference wrapper for the 11->128->128->6 GPU-parallel MJX PPO actor."""

    def __init__(self, weights_path: pathlib.Path) -> None:
        d = np.load(weights_path)
        self.w0, self.b0 = d["w0"].astype(np.float32), d["b0"].astype(np.float32)
        self.w2, self.b2 = d["w2"].astype(np.float32), d["b2"].astype(np.float32)
        self.w4, self.b4 = d["w4"].astype(np.float32), d["b4"].astype(np.float32)
        self.max_step_deg = d["max_step_deg"].astype(np.float32)
        self.pre_grasp_q_deg = d["pre_grasp_q_deg"].astype(np.float32)
        self.obs_dim = int(d["obs_dim"]) if "obs_dim" in d else 11

    @staticmethod
    def build_obs(
        cur_deg: np.ndarray,
        ee_pos: np.ndarray,
        fin_xyz: np.ndarray,
        grip_torque_nm: float,
        q_actual_grip_deg: float,
        q_cmd_grip_deg: float,
    ) -> np.ndarray:
        torque_norm = abs(float(grip_torque_nm)) / 3.35
        stall_deg = max(0.0, float(q_actual_grip_deg) - float(q_cmd_grip_deg))
        return np.concatenate([
            cur_deg.astype(np.float32) / 90.0,
            (ee_pos - fin_xyz).astype(np.float32) * 10.0,
            np.array([torque_norm, stall_deg / 15.0], dtype=np.float32),
        ], axis=0)

    def predict_cmd_deg(self, cur_deg: np.ndarray, obs: np.ndarray) -> np.ndarray:
        h = _elu(obs @ self.w0.T + self.b0)
        h = _elu(h @ self.w2.T + self.b2)
        raw_act = h @ self.w4.T + self.b4
        delta = np.tanh(raw_act) * self.max_step_deg
        return np.clip(cur_deg + delta, Q_LOW, Q_HIGH)


def evaluate(
    weights_path: pathlib.Path,
    xml_path: pathlib.Path,
    n_episodes: int = 20,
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

    rng = np.random.default_rng(seed)
    results = []

    for ep in range(n_episodes):
        q_jit = rng.uniform(-3.0, 3.0, size=5).astype(np.float32)
        init_knob_deg = float(rng.uniform(78.0, 90.0))
        damping = float(rng.uniform(0.08, 0.22))
        model.dof_damping[knob_dof] = damping

        mujoco.mj_resetData(model, data)
        q_deg = policy.pre_grasp_q_deg.copy()
        q_deg[:5] += q_jit
        data.qpos[:6] = np.radians(q_deg)
        data.qpos[knob_qadr] = math.radians(init_knob_deg)
        data.ctrl[:6] = np.radians(q_deg)
        mujoco.mj_forward(model, data)

        fin_xyz = data.site_xpos[fin_sid].copy().astype(np.float32)
        grasp_det = GraspContactDetector(torque_thresh_nm=0.60, stall_deg_thresh=3.0, debounce_steps=2)
        peak_ma = 0.0
        grasp_ever = False
        min_ee_z = float(data.site_xpos[gripper_sid][2])
        min_knob_deg = init_knob_deg
        min_dist_mm = 999.0

        for step in range(max_steps):
            cur_deg = np.degrees(data.qpos[:6]).astype(np.float32)
            ee_pos = data.site_xpos[gripper_sid].copy().astype(np.float32)
            min_ee_z = min(min_ee_z, float(ee_pos[2]))
            dist_m = float(np.linalg.norm(ee_pos - data.site_xpos[fin_sid]))
            min_dist_mm = min(min_dist_mm, dist_m * 1000.0)

            torque_nm = float(data.actuator_force[5])
            qa_deg = math.degrees(float(data.qpos[5]))
            qc_deg = math.degrees(float(data.ctrl[5]))
            obs = policy.build_obs(cur_deg, ee_pos, fin_xyz, torque_nm, qa_deg, qc_deg)
            cmd_deg = policy.predict_cmd_deg(cur_deg, obs)
            data.ctrl[:6] = np.radians(cmd_deg)

            for _ in range(20):  # 20 × 0.004 s = 0.08 s
                mujoco.mj_step(model, data)

            gr = grasp_det.update(float(data.actuator_force[5]), math.degrees(float(data.qpos[5])), math.degrees(float(data.ctrl[5])))
            peak_ma = max(peak_ma, gr.est_current_ma)
            if gr.grasp_confirmed:
                grasp_ever = True

            k_deg = math.degrees(float(data.qpos[knob_qadr]))
            min_knob_deg = min(min_knob_deg, k_deg)
            if k_deg < 2.0 and step > 15:
                break

        final_knob = math.degrees(float(data.qpos[knob_qadr]))
        ok = bool(final_knob < 10.0)
        results.append({
            "episode": ep,
            "success": ok,
            "grasp_confirmed": grasp_ever,
            "peak_current_ma": round(peak_ma, 1),
            "damping": round(damping, 3),
            "init_knob_deg": round(init_knob_deg, 1),
            "final_knob_deg": round(final_knob, 2),
            "min_knob_deg": round(min_knob_deg, 2),
            "min_dist_mm": round(min_dist_mm, 2),
            "min_ee_z_m": round(min_ee_z, 4),
            "steps": step + 1,
        })
        print(
            f"Ep {ep+1:2d}/{n_episodes} | ok={str(ok):5s} | grasp={str(grasp_ever):5s} ({peak_ma:6.1f}mA) | "
            f"d_min={min_dist_mm:5.1f}mm | min_z={min_ee_z:.3f}m | knob={init_knob_deg:4.1f}->{final_knob:5.1f}deg | steps={step+1}"
        )

    ok_n = sum(1 for r in results if r["success"])
    gr_n = sum(1 for r in results if r["grasp_confirmed"])
    summary = {
        "weights": str(weights_path),
        "simulator": "CPU MuJoCo pure contact physics (NO stove_knob_act, NO scripted coupling)",
        "episodes": n_episodes,
        "success_count": ok_n,
        "success_rate_pct": round(100.0 * ok_n / n_episodes, 1),
        "grasp_confirmed_count": gr_n,
        "mean_peak_current_ma": round(float(np.mean([r["peak_current_ma"] for r in results])), 1),
        "mean_final_knob_deg": round(float(np.mean([r["final_knob_deg"] for r in results])), 2),
        "median_final_knob_deg": round(float(np.median([r["final_knob_deg"] for r in results])), 2),
        "min_ee_z_m": round(float(min(r["min_ee_z_m"] for r in results)), 4),
        "results": results,
    }
    out_path = pathlib.Path("eval_contact_rl_pure_contact_report.json")
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nPURE-CONTACT RL EVAL SUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=pathlib.Path, default=pathlib.Path("sousarm_knob_contact_rl_v1_weights.npz"))
    ap.add_argument("--xml", type=pathlib.Path, default=pathlib.Path("assets/kitchen_station/mjcf/sousarm_mjx_rl.xml"))
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--max-steps", type=int, default=90)
    args = ap.parse_args()
    evaluate(args.weights, args.xml, n_episodes=args.episodes, max_steps=args.max_steps)
