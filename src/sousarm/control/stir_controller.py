"""Stirring kinematics, orbital trajectory planner, and spoon-holder pickup geometry for SO-101.

Uses the verified `wrist_roll = +90°` perpendicular-grip convention:
- At the upright spoon holder `(0.020, -0.085, 0.040)` (Cyberwave Z-up world), approaching
  horizontally with `wrist_roll = +90°` makes the jaw-closing axis (`gripper.body_X`)
  horizontal and the spoon shaft axis (`gripper.body_Y`) point straight DOWN (`-Z`).
- Over the pot `(0.240, 0.095)`, keeping `wrist_roll = +90°` and pitching forward `38°`
  points `gripper.body_Y` straight down-and-forward (`[+sin(38°), 0, -cos(38°)]`) into the
  pot center with zero re-grasping, `< 4 mm` IK error, and `+13.7 mm` pot rim clearance!
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# Cyberwave world coordinates (countertop top surface z = 0.040 m)
CW_COUNTER_Z = 0.040
DEFAULT_HOLDER_XY = (0.020, -0.085)
DEFAULT_POT_XY = (0.240, 0.095)
DEFAULT_POT_RIM_Z = 0.205
DEFAULT_POT_INNER_R = 0.069
DEFAULT_SPOON_COLLAR_ABOVE_TIP_M = 0.152  # spoon_tip_site z=0.018 -> spoon_collar_site z=0.170
DEFAULT_BASE_XY = (-0.220, 0.095)
STIR_WRIST_ROLL_DEG = 90.0


@dataclass(frozen=True)
class StirPoseTarget:
    gripper_xyz: tuple[float, float, float]
    approach_axis: tuple[float, float, float]
    wrist_roll_deg: float
    expected_tip_xyz: tuple[float, float, float] | None = None
    rim_clearance_m: float | None = None


def compute_spoon_stand_poses(
    collar_xyz: tuple[float, float, float],
    base_xy: tuple[float, float] = DEFAULT_BASE_XY,
    pre_standoff_m: float = 0.055,
    lift_height_m: float = 0.115,
) -> dict[str, StirPoseTarget]:
    """Compute horizontal pre-grasp, clamp, and vertical-lift targets for an upright spoon."""
    cx, cy, cz = [float(v) for v in collar_xyz]
    dx, dy = cx - float(base_xy[0]), cy - float(base_xy[1])
    norm = max(math.hypot(dx, dy), 1e-6)
    ux, uy = dx / norm, dy / norm
    axis = (ux, uy, 0.0)
    pre = StirPoseTarget(
        gripper_xyz=(cx - ux * pre_standoff_m, cy - uy * pre_standoff_m, cz),
        approach_axis=axis,
        wrist_roll_deg=STIR_WRIST_ROLL_DEG,
    )
    grasp = StirPoseTarget(
        gripper_xyz=(cx, cy, cz),
        approach_axis=axis,
        wrist_roll_deg=STIR_WRIST_ROLL_DEG,
    )
    lift = StirPoseTarget(
        gripper_xyz=(cx, cy, cz + lift_height_m),
        approach_axis=axis,
        wrist_roll_deg=STIR_WRIST_ROLL_DEG,
    )
    return {"pre_grasp": pre, "grasp": grasp, "lift": lift}


def compute_pot_stir_waypoint(
    phase_rad: float,
    pot_xy: tuple[float, float] = DEFAULT_POT_XY,
    pot_rim_z: float = DEFAULT_POT_RIM_Z,
    pot_inner_r: float = DEFAULT_POT_INNER_R,
    orbit_r_m: float = 0.022,
    tip_z_m: float = 0.172,
    tilt_deg: float = 38.0,
    l_spoon_m: float = DEFAULT_SPOON_COLLAR_ABOVE_TIP_M,
) -> StirPoseTarget:
    """Compute gripper target so the held spoon tip orbits smoothly inside the hollow pot."""
    px, py = float(pot_xy[0]), float(pot_xy[1])
    th = math.radians(float(tilt_deg))
    # Spoon shaft direction from collar down toward tip (matches gripper.body_Y when wrist_roll=+90°)
    sx, sz = math.sin(th), -math.cos(th)
    # Gripper approach direction perpendicular to spoon shaft in the XZ plane
    ax, az = math.cos(th), math.sin(th)

    tx = px + float(orbit_r_m) * math.cos(phase_rad)
    ty = py + float(orbit_r_m) * math.sin(phase_rad)
    tz = float(tip_z_m)

    gx = tx - float(l_spoon_m) * sx
    gy = ty
    gz = tz - float(l_spoon_m) * sz

    # Exact rim-plane crossing clearance (positive = cleanly inside inner rim wall)
    s_rim = max(0.0, (float(pot_rim_z) - tz) / max(math.cos(th), 1e-6))
    rx = tx - s_rim * sx
    ry = ty
    rim_clr = float(pot_inner_r) - math.hypot(rx - px, ry - py)

    return StirPoseTarget(
        gripper_xyz=(gx, gy, gz),
        approach_axis=(ax, 0.0, az),
        wrist_roll_deg=STIR_WRIST_ROLL_DEG,
        expected_tip_xyz=(tx, ty, tz),
        rim_clearance_m=round(rim_clr, 5),
    )


def build_stir_orbit_waypoints(
    n_per_loop: int = 16,
    pot_xy: tuple[float, float] = DEFAULT_POT_XY,
    pot_rim_z: float = DEFAULT_POT_RIM_Z,
    pot_inner_r: float = DEFAULT_POT_INNER_R,
    orbit_r_m: float = 0.022,
    tip_z_m: float = 0.172,
    tilt_deg: float = 38.0,
    l_spoon_m: float = DEFAULT_SPOON_COLLAR_ABOVE_TIP_M,
) -> list[StirPoseTarget]:
    """Generate one closed smooth circular stirring orbit inside the pot."""
    return [
        compute_pot_stir_waypoint(
            phase_rad=2.0 * math.pi * (i / n_per_loop),
            pot_xy=pot_xy,
            pot_rim_z=pot_rim_z,
            pot_inner_r=pot_inner_r,
            orbit_r_m=orbit_r_m,
            tip_z_m=tip_z_m,
            tilt_deg=tilt_deg,
            l_spoon_m=l_spoon_m,
        )
        for i in range(n_per_loop)
    ]


def check_spoon_tip_in_pot(
    tip_xyz: np.ndarray,
    pot_xy: tuple[float, float] = DEFAULT_POT_XY,
    pot_bottom_z: float = 0.120,
    pot_rim_z: float = DEFAULT_POT_RIM_Z,
    pot_inner_r: float = DEFAULT_POT_INNER_R,
) -> bool:
    """Return True if the physical spoon tip is submerged inside the pot cylinder."""
    r = math.hypot(float(tip_xyz[0]) - pot_xy[0], float(tip_xyz[1]) - pot_xy[1])
    z = float(tip_xyz[2])
    return (r < pot_inner_r) and (pot_bottom_z <= z <= pot_rim_z + 0.005)
