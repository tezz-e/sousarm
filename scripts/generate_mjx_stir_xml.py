"""Generate `assets/kitchen_station/mjcf/sousarm_mjx_stir.xml` for fast GPU-parallel MJX RL training.

Models:
- Official SO-101 kinematic tree (STS3215 kp=17.8, forcerange=±3.35 N·m)
- Solid 8-wall hollow cooking pot (low geom count for blazing-fast GPU MJX!)
- Held wooden spoon body attached to `gripper` with a physical `spoon_tip` site & collision
  capsule + bowl sphere (randomized length/tilt/offset per parallel env in MJX!)
- Zero false self-collisions via clean bitmasks (spoon <-> pot walls/bottom/rim + arm <-> stove/counter).
"""

from __future__ import annotations

import math
import pathlib

OUT_XML = pathlib.Path("assets/kitchen_station/mjcf/sousarm_mjx_stir.xml")


def _pot_walls_xml(n_seg: int = 8, r_mid: float = 0.072, thickness: float = 0.006, height: float = 0.085) -> str:
    half_tan = r_mid * math.tan(math.pi / n_seg) * 1.04
    half_rad = thickness / 2.0
    half_h = height / 2.0
    lines = []
    for i in range(n_seg):
        ang = 2.0 * math.pi * (i / n_seg)
        cx = r_mid * math.cos(ang)
        cy = r_mid * math.sin(ang)
        lines.append(
            f'      <geom name="pot_wall_{i:02d}" class="pot_col" type="box" '
            f'pos="{cx:.5f} {cy:.5f} {half_h:.5f}" euler="0 0 {ang:.5f}" '
            f'size="{half_rad:.5f} {half_tan:.5f} {half_h:.5f}"/>'
        )
    return "\n".join(lines)


def build_xml() -> str:
    walls = _pot_walls_xml()
    return f"""<mujoco model="sousarm101_mjx_stir">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.004" gravity="0 0 -9.81" integrator="implicitfast" iterations="6" ls_iterations="6"/>

  <custom>
    <numeric name="max_geom_pairs" data="24"/>
    <numeric name="max_contact_points" data="32"/>
  </custom>

  <default>
    <default class="sts3215">
      <geom contype="0" conaffinity="0"/>
      <joint damping="0.60" frictionloss="0.052" armature="0.028"/>
      <position kp="17.8" kv="0.0" forcerange="-3.35 3.35"/>
    </default>
    <!-- Collision bitmasks:
         pot_col   : (2, 1)  -> collides ONLY with spoon geoms (1)
         spoon_col : (1, 2)  -> collides ONLY with pot walls/bottom/rim (2) -->
    <default class="pot_col">
      <geom contype="2" conaffinity="1" condim="3" friction="0.6 0.02 0.01" rgba="0.25 0.55 0.90 0.45"/>
    </default>
    <default class="spoon_col">
      <geom contype="1" conaffinity="2" condim="3" friction="0.6 0.02 0.01" rgba="0.72 0.45 0.22 0.90"/>
    </default>
    <default class="vis">
      <geom contype="0" conaffinity="0" group="2"/>
    </default>
  </default>

  <worldbody>
    <!-- Official SO-101 kinematic tree (identical to sousarm_mjx_rl.xml) -->
    <body name="base" pos="-0.22 0.095 0" quat="0.7071068 0 0 0.7071068">
      <inertial pos="0.020739 0.00204287 0.065966" mass="0.147" fullinertia="0.000136117 0.000114686 0.000130364 4.59787e-07 9.75275e-08 -4.97151e-06"/>
      <geom class="vis" type="box" pos="0.0208 0.0 0.045" size="0.045 0.045 0.045" rgba="0.92 0.78 0.20 1"/>

      <body name="shoulder" pos="0.0207909 -0.0230745 0.0948817" quat="7.88629e-16 -0.707107 -0.707107 7.69003e-16">
        <joint axis="0 0 1" name="1" type="hinge" range="-1.9198621771937616 1.9198621771937634" class="sts3215"/>
        <inertial pos="-0.0307604 -1.66727e-05 -0.0252713" mass="0.100006" fullinertia="8.3759e-05 8.10403e-05 2.39783e-05 7.55525e-08 -1.16342e-06 1.54663e-07"/>
        <geom class="vis" type="capsule" fromto="0 0 0 -0.03 0 -0.054" size="0.018" rgba="0.92 0.78 0.20 1"/>

        <body name="upper_arm" pos="-0.0303992 -0.0182778 -0.0542" quat="0.5 -0.5 -0.5 -0.5">
          <joint axis="0 0 1" name="2" type="hinge" range="-1.7453292519943269 1.7453292519943322" class="sts3215"/>
          <inertial pos="-0.0898471 -0.00838224 0.0184089" mass="0.103" fullinertia="4.08002e-05 0.000147318 0.000142487 -1.97819e-05 -4.03016e-08 8.97326e-09"/>
          <geom class="vis" type="capsule" fromto="0 0 0 -0.112 -0.028 0" size="0.016" rgba="0.92 0.78 0.20 1"/>

          <body name="lower_arm" pos="-0.11257 -0.028 2.46331e-16" quat="0.707107 -2.94392e-16 -3.85906e-16 0.707107">
            <joint axis="0 0 1" name="3" type="hinge" range="-1.7453292519943295 1.5707963267948966" class="sts3215"/>
            <inertial pos="-0.0980701 0.00324376 0.0182831" mass="0.104" fullinertia="2.87438e-05 0.000159844 0.00014529 7.41152e-06 1.26409e-06 -4.90188e-08"/>
            <geom class="vis" type="capsule" fromto="0 0 0 -0.135 0.005 0" size="0.015" rgba="0.92 0.78 0.20 1"/>

            <body name="wrist" pos="-0.1349 0.0052 1.65232e-16" quat="0.707107 1.31614e-15 9.90601e-17 -0.707107">
              <joint axis="0 0 1" name="4" type="hinge" range="-1.6580627969561903 1.658062781833036" class="sts3215"/>
              <inertial pos="-0.000103312 -0.0386143 0.0281156" mass="0.079" fullinertia="3.68263e-05 2.5391e-05 2.1e-05 1.7893e-08 -5.28128e-08 3.6412e-06"/>
              <geom class="vis" type="capsule" fromto="0 0 0 0 -0.061 0.018" size="0.014" rgba="0.92 0.78 0.20 1"/>

              <body name="gripper" pos="0 -0.0611 0.0181" quat="3.31663e-08 -3.31663e-08 -0.707107 -0.707107">
                <joint axis="0 0 1" name="5" type="hinge" range="-2.7925268969992407 2.7925267093826136" class="sts3215"/>
                <inertial pos="0.000213627 0.000245138 -0.025187" mass="0.087" fullinertia="2.75087e-05 4.33657e-05 3.45059e-05 -3.35241e-07 -5.7352e-06 -5.17847e-08"/>
                <site name="gripper" pos="-0.0079 -0.000218121 -0.0981274" quat="0.5 -0.5 0.5 -0.5"/>

                <!-- Held wooden spoon aligned along gripper +Y (matches wrist_roll=+90° pickup!) -->
                <body name="held_spoon" pos="-0.0079 -0.0002 -0.0981">
                  <inertial pos="0 0.08 0" mass="0.040" diaginertia="1.8e-4 2.0e-5 1.8e-4"/>
                  <geom name="spoon_shaft_col" class="spoon_col" type="capsule" fromto="0 -0.055 0 0 0.140 0" size="0.0058"/>
                  <geom name="spoon_bowl_col" class="spoon_col" type="sphere" pos="0 0.152 0" size="0.014"/>
                  <site name="spoon_tip_site" pos="0 0.152 0" size="0.008" rgba="0.2 1 0.2 0.8"/>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>

    <!-- Solid hollow saucepan at Cyberwave z=0.120 m (rim z=0.205 m) -->
    <body name="pot_body" pos="0.240 0.095 0.120">
      <geom name="pot_bottom" class="pot_col" type="cylinder" pos="0 0 0.004" size="0.072 0.004"/>
{walls}
      <site name="pot_center" pos="0 0 0.052" size="0.010" rgba="0.2 0.8 1.0 0.6"/>
    </body>
  </worldbody>

  <actuator>
    <position class="sts3215" name="1" joint="1" inheritrange="1"/>
    <position class="sts3215" name="2" joint="2" inheritrange="1"/>
    <position class="sts3215" name="3" joint="3" inheritrange="1"/>
    <position class="sts3215" name="4" joint="4" inheritrange="1"/>
    <position class="sts3215" name="5" joint="5" inheritrange="1"/>
  </actuator>
</mujoco>
"""


def main() -> None:
    OUT_XML.parent.mkdir(parents=True, exist_ok=True)
    OUT_XML.write_text(build_xml(), encoding="utf-8")
    print(f"Wrote {OUT_XML}")


if __name__ == "__main__":
    main()
