"""Pure-NumPy inference wrapper for SousArm101 Residual MJX Contact-RL Stirring policy."""

from __future__ import annotations

import math
import pathlib

import numpy as np


class StirRLPolicy:
    """16-D -> 128 -> 128 -> 5 residual actor around the verified `wrist_roll=+90°` stir orbit."""

    def __init__(self, weights_path: pathlib.Path = pathlib.Path("sousarm_stir_rl_weights.npz")) -> None:
        w = np.load(weights_path)
        self.w0 = w["w0"].astype(np.float32)
        self.b0 = w["b0"].astype(np.float32)
        self.w2 = w["w2"].astype(np.float32)
        self.b2 = w["b2"].astype(np.float32)
        self.w4 = w["w4"].astype(np.float32)
        self.b4 = w["b4"].astype(np.float32)
        self.max_residual_deg = float(w["max_residual_deg"])
        self.orbit_r_m = float(w["orbit_r_m"])
        self.target_tip_z_offset = float(w["target_tip_z_offset"])
        self.base_orbit_deg = w["base_orbit_deg"].astype(np.float32)
        self.n_orbit = int(self.base_orbit_deg.shape[0])
        self.q_low = np.array([-110.0, -100.0, -100.0, -95.0, -160.0], dtype=np.float32)
        self.q_high = np.array([110.0, 100.0, 90.0, 95.0, 160.0], dtype=np.float32)

    @staticmethod
    def _elu(x: np.ndarray) -> np.ndarray:
        return np.where(x > 0.0, x, np.exp(np.clip(x, -20.0, 0.0)) - 1.0)

    def build_obs(
        self,
        q_deg_5: np.ndarray,
        tip_xyz: np.ndarray,
        pot_origin_xyz: np.ndarray,
        step_idx: int,
        prev_act_5: np.ndarray,
        pot_inner_r: float = 0.069,
    ) -> np.ndarray:
        phase = (step_idx % self.n_orbit) * (2.0 * math.pi / self.n_orbit)
        target_xyz = np.array([
            pot_origin_xyz[0] + self.orbit_r_m * math.cos(phase),
            pot_origin_xyz[1] + self.orbit_r_m * math.sin(phase),
            pot_origin_xyz[2] + self.target_tip_z_offset,
        ], dtype=np.float32)
        err_xyz = (np.asarray(tip_xyz, dtype=np.float32) - target_xyz) * 10.0
        r_tip = float(np.linalg.norm(np.asarray(tip_xyz[:2], dtype=np.float32) - np.asarray(pot_origin_xyz[:2], dtype=np.float32)))
        rim_margin = (pot_inner_r - r_tip) * 10.0
        return np.concatenate([
            (np.asarray(q_deg_5, dtype=np.float32) / 90.0),
            np.array([math.sin(phase), math.cos(phase)], dtype=np.float32),
            err_xyz,
            np.array([rim_margin], dtype=np.float32),
            np.asarray(prev_act_5, dtype=np.float32),
        ], axis=0)

    def predict(self, obs: np.ndarray, step_idx: int) -> tuple[np.ndarray, np.ndarray]:
        """Return (cmd_deg_5, normalized_residual_act_5)."""
        h = self._elu(obs @ self.w0.T + self.b0)
        h = self._elu(h @ self.w2.T + self.b2)
        act_t = np.tanh(h @ self.w4.T + self.b4).astype(np.float32)
        base_deg = self.base_orbit_deg[step_idx % self.n_orbit]
        cmd_deg = np.clip(base_deg + act_t * self.max_residual_deg, self.q_low, self.q_high).astype(np.float32)
        return cmd_deg, act_t
