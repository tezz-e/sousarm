"""Local MuJoCo physics backend with coupled thermal-fluid foam & pixel-based overhead camera."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import mujoco
import numpy as np

from sousarm.backends.base import RobotBackend
from sousarm.config import SousArmConfig
from sousarm.perception.foam_detector import PotROI
from sousarm.perception.wrist_scanner import project_world_to_pixel
from sousarm.sim.thermal_model import ThermalFoamModel

CANONICAL_TO_MJCF = {
    "shoulder_pan": "1",
    "shoulder_lift": "2",
    "elbow_flex": "3",
    "wrist_flex": "4",
    "wrist_roll": "5",
    "gripper": "6",
}


class LocalMuJoCoBackend(RobotBackend):
    """Runs official SO-101 + dual-burner hotplate stove in MuJoCo at 0 credits."""

    def __init__(
        self,
        scene_xml: str | Path = "assets/kitchen_station/mjcf/sousarm_scene.xml",
        config: SousArmConfig | None = None,
        frame_size: int = 360,
        pot_radius_px: int = 115,
        rng_seed: int = 0,
        stove_z_offset: float = 0.0,
    ) -> None:
        self.cfg = config or SousArmConfig()
        self.model = mujoco.MjModel.from_xml_path(str(scene_xml))
        self.stove_z_offset = float(stove_z_offset)
        self.stove_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "stove_chassis")
        if self.stove_z_offset != 0.0:
            for body_name in ("stove_chassis", "spoon_rest"):
                bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, body_name)
                if bid >= 0:
                    self.model.body_pos[bid, 2] += self.stove_z_offset
            counter_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "countertop")
            if counter_gid >= 0:
                self.model.geom_pos[counter_gid, 2] += self.stove_z_offset
        self._base_stove_xy = self.model.body_pos[self.stove_body_id, :2].copy()
        self.data = mujoco.MjData(self.model)
        self.frame_size = frame_size
        self.pot_roi = PotROI(cx=frame_size // 2, cy=frame_size // 2, radius=pot_radius_px)
        self.rng = np.random.default_rng(rng_seed)

        self.jnt_ids = {k: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, v) for k, v in CANONICAL_TO_MJCF.items()}
        self.act_ids = {k: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, v) for k, v in CANONICAL_TO_MJCF.items()}
        self.qpos_adr = {k: self.model.jnt_qposadr[j] for k, j in self.jnt_ids.items()}

        self.foam_jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "foam_height_joint")
        self.foam_act_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "foam_height_act")
        self.knob_jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "stove_knob_joint")
        self.knob_act_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "stove_knob_act")

        self.gripper_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "gripper")
        self.knob_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "knob_grip_site")
        self.wrist_cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam")

        self.thermal = ThermalFoamModel(self.cfg.thermal)
        self.alerts: list[dict[str, str]] = []
        self._prev_gripper_pos: np.ndarray | None = None
        self._knob_target_rad = math.radians(self.cfg.workspace.knob_on_deg)
        self.reset()

    def reset(
        self,
        initial_foam_m: float = 0.030,
        initial_knob_deg: float = 90.0,
        home_deg: dict[str, float] | None = None,
    ) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.alerts.clear()
        self._knob_target_rad = math.radians(max(0.0, min(90.0, initial_knob_deg)))
        self.data.qpos[self.model.jnt_qposadr[self.knob_jnt_id]] = self._knob_target_rad
        self.data.ctrl[self.knob_act_id] = self._knob_target_rad

        self.thermal.reset(initial_height_m=initial_foam_m, knob_normalized=initial_knob_deg / 90.0)
        foam_slide = max(0.0, min(0.065, initial_foam_m - self.cfg.thermal.h_min))
        self.data.qpos[self.model.jnt_qposadr[self.foam_jnt_id]] = foam_slide
        self.data.ctrl[self.foam_act_id] = foam_slide

        if home_deg:
            for k, deg in home_deg.items():
                if k in self.qpos_adr:
                    rad = math.radians(deg)
                    self.data.qpos[self.qpos_adr[k]] = rad
                    self.data.ctrl[self.act_ids[k]] = rad

        mujoco.mj_forward(self.model, self.data)
        self._prev_gripper_pos = self.data.site_xpos[self.gripper_site_id].copy()

    def get_joints_deg(self) -> dict[str, float]:
        return {k: math.degrees(float(self.data.qpos[adr])) for k, adr in self.qpos_adr.items()}

    def set_joints_deg(self, targets_deg: dict[str, float]) -> None:
        for k, deg in targets_deg.items():
            if k in self.act_ids:
                self.data.ctrl[self.act_ids[k]] = math.radians(float(deg))

    def set_stove_offset_xy(self, dx: float, dy: float) -> None:
        """Physically shift stove_chassis (and knob_fin_col) in XY so physics matches rendered frames."""
        if self.stove_body_id >= 0:
            self.model.body_pos[self.stove_body_id, 0] = self._base_stove_xy[0] + float(dx)
            self.model.body_pos[self.stove_body_id, 1] = self._base_stove_xy[1] + float(dy)
            mujoco.mj_forward(self.model, self.data)

    def get_gripper_telemetry(self) -> tuple[float, float, float]:
        """Return (torque_nm, q_actual_deg, q_cmd_deg) for the STS3215 gripper servo."""
        act_id = self.act_ids["gripper"]
        torque_nm = float(self.data.actuator_force[act_id])
        q_actual_deg = math.degrees(float(self.data.qpos[self.qpos_adr["gripper"]]))
        q_cmd_deg = math.degrees(float(self.data.ctrl[act_id]))
        return torque_nm, q_actual_deg, q_cmd_deg

    @property
    def knob_angle_deg(self) -> float:
        return math.degrees(float(self.data.qpos[self.model.jnt_qposadr[self.knob_jnt_id]]))

    @property
    def gripper_pos(self) -> np.ndarray:
        return self.data.site_xpos[self.gripper_site_id].copy()

    @property
    def knob_pos(self) -> np.ndarray:
        return self.data.site_xpos[self.knob_site_id].copy()

    def step_physics(self, dt: float = 0.1, is_gripping_knob: bool = False, stirring_active: bool = False, lighting_noise: float = 0.0) -> None:
        """Advance MuJoCo + coupled thermal foam ODE + mechanical knob coupling."""
        n_sub = max(1, int(round(dt / self.model.opt.timestep)))
        for _ in range(n_sub):
            if is_gripping_knob:
                # Mechanical jaw lock: gripper wrist_roll drives the front-panel stove knob!
                wrist_roll_rad = float(self.data.qpos[self.qpos_adr["wrist_roll"]])
                dist = float(np.linalg.norm(self.data.site_xpos[self.gripper_site_id] - self.data.site_xpos[self.knob_site_id]))
                if dist < 0.045:
                    self._knob_target_rad = float(np.clip(wrist_roll_rad, 0.0, math.pi / 2.0))
            self.data.ctrl[self.knob_act_id] = self._knob_target_rad
            mujoco.mj_step(self.model, self.data)

        cur_g = self.data.site_xpos[self.gripper_site_id].copy()
        tip_speed = 0.0
        if stirring_active and self._prev_gripper_pos is not None:
            tip_speed = float(np.linalg.norm(cur_g - self._prev_gripper_pos) / max(dt, 1e-6))
        self._prev_gripper_pos = cur_g

        # Coupled thermal model reads ACTUAL MuJoCo knob angle!
        theta_knob = float(np.clip(self.knob_angle_deg / 90.0, 0.0, 1.0))
        new_h = self.thermal.step(dt=dt, knob_normalized=theta_knob, stir_tip_speed_mps=tip_speed)
        foam_slide = max(0.0, min(0.065, new_h - self.cfg.thermal.h_min))
        self.data.ctrl[self.foam_act_id] = foam_slide
        self._last_lighting_noise = lighting_noise

    def get_overhead_frame(self) -> np.ndarray:
        """Render top-down RGB frame directly from MuJoCo foam_height_joint & burner state."""
        s = self.frame_size
        cx = cy = s // 2
        r_pot = self.pot_roi.radius
        frame = np.full((s, s, 3), (218, 216, 210), dtype=np.uint8)  # light countertop

        # White hotplate deck edge underneath pot
        cv2.rectangle(frame, (cx - r_pot - 42, cy - r_pot - 120), (cx + r_pot + 42, cy + r_pot + 30), (242, 242, 238), -1)
        # Chrome drip bowl & active coil glow (fades when knob turns OFF!)
        knob_frac = max(0.0, min(1.0, self.knob_angle_deg / 90.0))
        cv2.circle(frame, (cx, cy), r_pot + 14, (195, 200, 205), -1)
        coil_col = (int(40 + 20 * knob_frac), int(40 + 40 * knob_frac), int(45 + 170 * knob_frac))
        cv2.circle(frame, (cx, cy), r_pot + 8, coil_col, 5)

        # Dark anodized saucepan body & interior cavity
        cv2.circle(frame, (cx, cy), r_pot, (36, 36, 40), -1)
        # Side bakelite handle (+Y -> right/down in image)
        cv2.rectangle(frame, (cx - 10, cy + r_pot - 2), (cx + 10, cy + r_pot + 52), (24, 24, 28), -1)

        # Perspective-driven foam expansion from ACTUAL MuJoCo prismatic joint qpos!
        foam_q = float(self.data.qpos[self.model.jnt_qposadr[self.foam_jnt_id]])
        foam_frac = float(np.clip(foam_q / 0.065, 0.0, 1.0))
        r_foam = int(r_pot * (0.38 + 0.61 * foam_frac))
        if r_foam > 2:
            # Slightly cream-white simmering foam with subtle micro-bubbles
            cv2.circle(frame, (cx, cy), r_foam, (238, 244, 246), -1)
            cv2.circle(frame, (cx, cy), max(2, int(r_foam * 0.90)), (230, 236, 240), -1)

        # Outer thin metallic flared rim ring
        cv2.circle(frame, (cx, cy), r_pot, (150, 154, 160), 3)

        # Optional subtle lighting jitter for robustness trials
        noise_amp = getattr(self, "_last_lighting_noise", 0.0)
        if noise_amp > 0.0:
            jitter = self.rng.normal(0.0, noise_amp, frame.shape).astype(np.float32)
            frame = np.clip(frame.astype(np.float32) + jitter, 0, 255).astype(np.uint8)
        return frame

    def get_wrist_camera_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Return world-frame (pos[3], rot_mat[3,3]) of the SO-101 wrist_cam."""
        cam_pos = self.data.cam_xpos[self.wrist_cam_id].copy()
        cam_mat = self.data.cam_xmat[self.wrist_cam_id].reshape(3, 3).copy()
        return cam_pos, cam_mat

    def get_wrist_frame(
        self,
        stove_offset_xy: tuple[float, float] = (0.0, 0.0),
        width: int = 320,
        height: int = 240,
        fovy_deg: float = 58.0,
    ) -> np.ndarray:
        """Render a pinhole RGB frame from the live wrist_cam pose (no OpenGL required).

        Projects the kitchen scene objects (stove deck, glowing burner coil, pot,
        foam disk, rotary knob, milk carton with blue band, amber spice jar) using
        MuJoCo's actual ``cam_xpos`` / ``cam_xmat`` so objects move realistically as
        the SO-101 arm sweeps around.
        """
        cam_pos, cam_mat = self.get_wrist_camera_pose()
        dx, dy = stove_offset_xy
        frame = np.full((height, width, 3), (212, 210, 204), dtype=np.uint8)

        def _proj(pt: tuple[float, float, float]) -> tuple[int, int, float] | None:
            p = project_world_to_pixel(pt, cam_pos, cam_mat, width, height, fovy_deg)
            if p is None:
                return None
            return (int(round(p[0])), int(round(p[1])), p[2])

        def _px_radius(radius_m: float, depth_m: float) -> int:
            f = (height / 2.0) / math.tan(math.radians(fovy_deg) / 2.0)
            return max(2, int(round(f * radius_m / max(depth_m, 0.05))))

        # Order back-to-front by approximate depth
        draw_list: list[tuple[float, object]] = []
        dz = self.stove_z_offset

        # 1. Stove deck anchor (flat white body)
        deck_p = _proj((0.22 + dx, 0.00 + dy, 0.055 + dz))
        if deck_p is not None:
            u, v, d = deck_p
            rw = _px_radius(0.11, d)
            rh = _px_radius(0.19, d)
            draw_list.append((d, lambda f, u=u, v=v, rw=rw, rh=rh: cv2.rectangle(f, (u - rw, v - rh), (u + rw, v + rh), (242, 242, 238), -1)))

        # 2. Active burner coil (glows red when knob > 0 deg, dark when OFF)
        knob_frac = max(0.0, min(1.0, self.knob_angle_deg / 90.0))
        coil_p = _proj((0.240 + dx, 0.095 + dy, 0.082 + dz))
        if coil_p is not None:
            u, v, d = coil_p
            r_c = _px_radius(0.085, d)
            col = (int(42 + 18 * knob_frac), int(42 + 35 * knob_frac), int(45 + 185 * knob_frac))
            draw_list.append((d - 0.001, lambda f, u=u, v=v, r=r_c, c=col: cv2.circle(f, (u, v), r, c, -1)))

        # 3. Cooking pot + rising foam disk
        pot_p = _proj((0.240 + dx, 0.095 + dy, 0.140 + dz))
        if pot_p is not None:
            u, v, d = pot_p
            r_pot = _px_radius(0.075, d)
            foam_q = float(self.data.qpos[self.model.jnt_qposadr[self.foam_jnt_id]])
            foam_frac = float(np.clip(foam_q / 0.065, 0.0, 1.0))
            r_foam = max(2, int(round(r_pot * (0.38 + 0.61 * foam_frac))))
            draw_list.append((d - 0.002, lambda f, u=u, v=v, rp=r_pot, rf=r_foam: (
                cv2.circle(f, (u, v), rp, (36, 36, 40), -1),
                cv2.circle(f, (u, v), rf, (238, 244, 246), -1),
                cv2.circle(f, (u, v), rp, (150, 154, 160), 2),
            )))

        # 4. Front-panel rotary stove knob
        knob_p = _proj((0.118 + dx, 0.095 + dy, 0.040 + dz))
        if knob_p is not None:
            u, v, d = knob_p
            r_k = _px_radius(0.019, d)
            ang = math.radians(self.knob_angle_deg)
            dx_k = int(round(r_k * 0.9 * math.cos(ang)))
            dy_k = int(round(r_k * 0.9 * math.sin(ang)))
            draw_list.append((d - 0.003, lambda f, u=u, v=v, r=r_k, dxk=dx_k, dyk=dy_k: (
                cv2.circle(f, (u, v), r, (28, 28, 32), -1),
                cv2.line(f, (u - dxk, v - dyk), (u + dxk, v + dyk), (235, 235, 240), 2),
            )))

        # 5. Milk carton (white box + blue band) at Cyberwave coords (0.42, 0.24, 0.14)
        milk_p = _proj((0.42, 0.24, 0.14 + dz))
        if milk_p is not None:
            u, v, d = milk_p
            rw = _px_radius(0.036, d)
            rh = _px_radius(0.065, d)
            draw_list.append((d, lambda f, u=u, v=v, rw=rw, rh=rh: (
                cv2.rectangle(f, (u - rw, v - int(rh * 1.4)), (u + rw, v + int(rh * 1.4)), (245, 245, 245), -1),
                cv2.rectangle(f, (u - rw, v - rh // 2), (u + rw, v + rh // 2), (210, 95, 25), -1),
            )))

        # 6. Spice jar (amber body + dark cap) at Cyberwave coords (0.42, -0.22, 0.084)
        spice_p = _proj((0.42, -0.22, 0.084 + dz))
        if spice_p is not None:
            u, v, d = spice_p
            r_s = _px_radius(0.023, d)
            draw_list.append((d, lambda f, u=u, v=v, r=r_s: (
                cv2.circle(f, (u, v), r, (30, 125, 210), -1),
                cv2.circle(f, (u, v - r // 3), max(2, int(r * 0.7)), (45, 40, 38), -1),
            )))

        for _, fn in sorted(draw_list, key=lambda item: item[0], reverse=True):
            fn(frame)

        noise_amp = getattr(self, "_last_lighting_noise", 0.0)
        if noise_amp > 0.0:
            jitter = self.rng.normal(0.0, noise_amp, frame.shape).astype(np.float32)
            frame = np.clip(frame.astype(np.float32) + jitter, 0, 255).astype(np.uint8)
        return frame

    def emit_alert(self, name: str, description: str, severity: str = "critical") -> None:
        self.alerts.append({"name": name, "description": description, "severity": severity})

    def close(self) -> None:
        pass
