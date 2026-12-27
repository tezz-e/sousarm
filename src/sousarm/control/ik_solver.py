"""Damped Least Squares (DLS) Jacobian IK solver over the official SO-101 MuJoCo model."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import mujoco
import numpy as np

ARM_JOINTS = ("1", "2", "3", "4", "5")
CANONICAL_FROM_MJCF = {
    "1": "shoulder_pan",
    "2": "shoulder_lift",
    "3": "elbow_flex",
    "4": "wrist_flex",
    "5": "wrist_roll",
    "6": "gripper",
}


@dataclass(frozen=True)
class IKResult:
    joints_deg: dict[str, float]
    joints_rad: np.ndarray
    pos_error_m: float
    axis_error_rad: float
    converged: bool
    iterations: int


class SO101IKSolver:
    """Solves 5-DOF arm pose (xyz + tool pointing axis) via MuJoCo mj_jacSite DLS."""

    def __init__(self, scene_xml: str | Path = "assets/kitchen_station/mjcf/sousarm_scene.xml") -> None:
        self.model = mujoco.MjModel.from_xml_path(str(scene_xml))
        self.data = mujoco.MjData(self.model)
        self.site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "gripper")
        if self.site_id < 0:
            raise ValueError("Missing 'gripper' site in MJCF model.")

        self.arm_jnt_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ARM_JOINTS]
        self.arm_qpos_adr = np.array([self.model.jnt_qposadr[j] for j in self.arm_jnt_ids], dtype=int)
        self.arm_dof_adr = np.array([self.model.jnt_dofadr[j] for j in self.arm_jnt_ids], dtype=int)
        self.q_low = np.array([self.model.jnt_range[j, 0] for j in self.arm_jnt_ids], dtype=float)
        self.q_high = np.array([self.model.jnt_range[j, 1] for j in self.arm_jnt_ids], dtype=float)
        self.gripper_jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "6")

        # Determine gripper site's local forward axis at q=0 (tool pointing direction).
        self.data.qpos[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self._tool_local_axis = self._detect_tool_axis()

    def _detect_tool_axis(self) -> np.ndarray:
        """Infer unit tool axis pointing outward from wrist toward gripper tip."""
        wrist_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "wrist")
        g_pos = self.data.site_xpos[self.site_id]
        w_pos = self.data.xpos[wrist_id]
        world_dir = g_pos - w_pos
        world_dir /= np.linalg.norm(world_dir) + 1e-12
        site_mat = self.data.site_xmat[self.site_id].reshape(3, 3)
        local_dir = site_mat.T @ world_dir
        # Snap to dominant cardinal local axis
        idx = int(np.argmax(np.abs(local_dir)))
        axis = np.zeros(3)
        axis[idx] = np.sign(local_dir[idx])
        return axis

    def forward_kinematics(self, q_arm_rad: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (gripper_pos_world, tool_axis_world) for 5-element arm angle array."""
        self.data.qpos[self.arm_qpos_adr] = q_arm_rad
        mujoco.mj_forward(self.model, self.data)
        pos = self.data.site_xpos[self.site_id].copy()
        mat = self.data.site_xmat[self.site_id].reshape(3, 3)
        axis = mat @ self._tool_local_axis
        axis /= np.linalg.norm(axis) + 1e-12
        return pos, axis

    def solve(
        self,
        target_pos: tuple[float, float, float] | np.ndarray,
        target_axis: tuple[float, float, float] | np.ndarray | None = None,
        q_init: np.ndarray | None = None,
        wrist_roll_rad: float | None = None,
        damping: float = 0.04,
        pos_weight: float = 1.0,
        axis_weight: float = 0.35,
        max_iters: int = 250,
        pos_tol: float = 0.004,
        axis_tol: float = 0.12,
        restarts: int = 4,
    ) -> IKResult:
        p_des = np.asarray(target_pos, dtype=float)
        a_des = None
        if target_axis is not None:
            a_des = np.asarray(target_axis, dtype=float)
            a_des /= np.linalg.norm(a_des) + 1e-12

        # Seed candidates: caller seed + elbow-up neutral poses aimed toward target yaw.
        pan_guess = math.atan2(p_des[1], max(p_des[0], 1e-4))
        seeds: list[np.ndarray] = []
        if q_init is not None:
            seeds.append(np.asarray(q_init, dtype=float).copy())
        for lift, elbow, wrist in [
            (-0.35, 0.70, 0.50),
            (0.20, -0.45, 0.60),
            (-0.85, 1.05, 0.90),
            (0.00, 0.00, 0.00),
        ]:
            seeds.append(np.array([-pan_guess, lift, elbow, wrist, 0.0], dtype=float))

        best: IKResult | None = None
        jacp = np.zeros((3, self.model.nv), dtype=float)
        jacr = np.zeros((3, self.model.nv), dtype=float)

        for seed in seeds[: max(1, restarts + (1 if q_init is not None else 0))]:
            q = np.clip(seed.copy(), self.q_low, self.q_high)
            if wrist_roll_rad is not None:
                q[4] = float(np.clip(wrist_roll_rad, self.q_low[4], self.q_high[4]))

            for it in range(1, max_iters + 1):
                p_cur, a_cur = self.forward_kinematics(q)
                ep = p_des - p_cur
                pos_err = float(np.linalg.norm(ep))

                if a_des is not None:
                    dot = float(np.clip(np.dot(a_cur, a_des), -1.0, 1.0))
                    axis_err = math.acos(dot)
                    er = np.cross(a_cur, a_des)
                else:
                    axis_err = 0.0
                    er = np.zeros(3)

                if pos_err <= pos_tol and (a_des is None or axis_err <= axis_tol):
                    res = self._pack(q, pos_err, axis_err, True, it)
                    if best is None or res.pos_error_m + 0.05 * res.axis_error_rad < best.pos_error_m + 0.05 * best.axis_error_rad:
                        best = res
                    break

                mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.site_id)
                cols = self.arm_dof_adr[:4] if wrist_roll_rad is not None else self.arm_dof_adr
                Jp = jacp[:, cols] * pos_weight
                if a_des is not None:
                    Jr = jacr[:, cols] * axis_weight
                    J = np.vstack([Jp, Jr])
                    e = np.concatenate([ep * pos_weight, er * axis_weight])
                else:
                    J = Jp
                    e = ep * pos_weight

                JTJ = J @ J.T + (damping ** 2) * np.eye(J.shape[0])
                dq = J.T @ np.linalg.solve(JTJ, e)
                # Cap per-iteration step for stability near singularities
                max_dq = float(np.max(np.abs(dq)))
                if max_dq > 0.25:
                    dq *= 0.25 / max_dq

                if wrist_roll_rad is not None:
                    q[:4] = np.clip(q[:4] + dq, self.q_low[:4], self.q_high[:4])
                    q[4] = float(np.clip(wrist_roll_rad, self.q_low[4], self.q_high[4]))
                else:
                    q = np.clip(q + dq, self.q_low, self.q_high)
            else:
                p_cur, a_cur = self.forward_kinematics(q)
                pos_err = float(np.linalg.norm(p_des - p_cur))
                axis_err = math.acos(float(np.clip(np.dot(a_cur, a_des), -1.0, 1.0))) if a_des is not None else 0.0
                res = self._pack(q, pos_err, axis_err, False, max_iters)
                if best is None or res.pos_error_m + 0.05 * res.axis_error_rad < best.pos_error_m + 0.05 * best.axis_error_rad:
                    best = res

            if best is not None and best.converged:
                break

        assert best is not None
        return best

    def _pack(self, q_rad: np.ndarray, pos_err: float, axis_err: float, converged: bool, iters: int) -> IKResult:
        joints_deg = {
            CANONICAL_FROM_MJCF[name]: math.degrees(float(q_rad[i]))
            for i, name in enumerate(ARM_JOINTS)
        }
        return IKResult(
            joints_deg=joints_deg,
            joints_rad=q_rad.copy(),
            pos_error_m=pos_err,
            axis_error_rad=axis_err,
            converged=converged,
            iterations=iters,
        )
