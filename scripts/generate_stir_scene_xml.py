"""Generate `assets/kitchen_station/mjcf/sousarm_stir_scene.xml` with exact SI hollow-cavity colliders.

Matches live Cyberwave `SousArm101 Kitchen` world coordinates (countertop top z=0.040 m):
- `so101` base at (-0.220, 0.095, 0.000) facing +X (uses official SO-101 STL meshes & wrist_cam!)
- `hotplate_stove` at (0.240, 0.000, 0.040), pot center (0.240, 0.095), bottom z=0.120, rim z=0.205
- `spoon_holder` hollow ceramic crock at (0.020, -0.085, 0.040), height=0.095 m, inner_r=0.025 m
- `wooden_spoon` freejoint body standing upright inside holder at (0.020, -0.085, 0.048),
  bowl bottom z=0.048, grip collar center z=0.218 (0.170 m above tip), handle tail z=0.286
- Real primitive jaw-pad colliders on `fixed_jaw` and `moving_jaw` (no `contype=0` cheat!)
- Both `external_cam` (front-side 3/4 view matching MolmoAct2 / LeRobot) and `overhead_cam` and `wrist_cam`.
"""

from __future__ import annotations

import math
import pathlib

OUT_XML = pathlib.Path("assets/kitchen_station/mjcf/sousarm_stir_scene.xml")


def _ring_boxes_xml(
    prefix: str,
    n_seg: int,
    r_mid: float,
    thickness: float,
    height: float,
    z_base: float,
    rgba: str,
    mass_each: float,
    cls: str = "collision",
    indent: str = "      ",
) -> str:
    lines = []
    # Half-width tangential with tiny overlap so zero gaps remain around the rim
    half_tan = r_mid * math.tan(math.pi / n_seg) * 1.03
    half_rad = thickness / 2.0
    half_h = height / 2.0
    cz = z_base + half_h
    for i in range(n_seg):
        ang = 2.0 * math.pi * (i / n_seg)
        cx = r_mid * math.cos(ang)
        cy = r_mid * math.sin(ang)
        lines.append(
            f'{indent}<geom name="{prefix}_wall_{i:02d}_col" class="{cls}" type="box" '
            f'pos="{cx:.5f} {cy:.5f} {cz:.5f}" euler="0 0 {ang:.5f}" '
            f'size="{half_rad:.5f} {half_tan:.5f} {half_h:.5f}" mass="{mass_each:.5f}" rgba="{rgba}"/>'
        )
    return "\n".join(lines)


def build_xml() -> str:
    pot_walls = _ring_boxes_xml(
        "pot", n_seg=12, r_mid=0.072, thickness=0.006, height=0.085, z_base=0.0,
        rgba="0.25 0.55 0.90 0.45", mass_each=0.045,
    )
    holder_walls = _ring_boxes_xml(
        "holder", n_seg=8, r_mid=0.0285, thickness=0.007, height=0.088, z_base=0.008,
        rgba="0.25 0.55 0.90 0.45", mass_each=0.022,
    )

    return f"""<mujoco model="sousarm101_stir_scene">
  <compiler angle="radian" meshdir="../../so101/extracted/SO101/assets" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" iterations="25" ls_iterations="12"/>

  <visual>
    <quality shadowsize="2048"/>
    <headlight diffuse="0.32 0.32 0.32" ambient="0.28 0.28 0.30" specular="0.12 0.12 0.12"/>
    <rgba haze="0.18 0.22 0.28 1"/>
    <global offwidth="640" offheight="480"/>
  </visual>

  <default>
    <default class="sts3215">
      <geom contype="0" conaffinity="0"/>
      <joint damping="0.60" frictionloss="0.052" armature="0.028"/>
      <position kp="17.8" kv="0.0" forcerange="-3.35 3.35"/>
    </default>
    <default class="visual">
      <geom group="2" contype="0" conaffinity="0" density="0" mass="0"/>
    </default>
    <default class="collision">
      <geom group="3" contype="1" conaffinity="1" condim="4" friction="0.9 0.03 0.01" solref="0.006 1" solimp="0.92 0.97 0.001" rgba="0.20 0.75 0.35 0.45"/>
    </default>
    <default class="pad">
      <geom group="3" type="box" contype="1" conaffinity="1" condim="4" friction="2.6 0.08 0.02" solref="0.006 1" solimp="0.92 0.97 0.001" rgba="0.90 0.80 0.15 0.55"/>
    </default>
  </default>

  <asset>
    <!-- SO-101 visual meshes -->
    <mesh file="rotation_pitch_so101_v1.stl"/>
    <mesh file="moving_jaw_so101_v1.stl"/>
    <mesh file="sts3215_03a_v1.stl"/>
    <mesh file="motor_holder_so101_wrist_v1.stl"/>
    <mesh file="wrist_roll_follower_so101_v1.stl"/>
    <mesh file="base_so101_v2.stl"/>
    <mesh file="under_arm_so101_v1.stl"/>
    <mesh file="wrist_roll_pitch_so101_v2.stl"/>
    <mesh file="waveshare_mounting_plate_so101_v2.stl"/>
    <mesh file="sts3215_03a_no_horn_v1.stl"/>
    <mesh file="motor_holder_so101_base_v1.stl"/>
    <mesh file="base_motor_holder_so101_v1.stl"/>
    <mesh file="upper_arm_so101_v1.stl"/>

    <!-- Kitchen station visual meshes -->
    <mesh name="stove_chassis_m" file="../../../../kitchen_station/meshes/stove_chassis.stl"/>
    <mesh name="drip_bowl_m" file="../../../../kitchen_station/meshes/drip_bowl.stl"/>
    <mesh name="burner_coil_m" file="../../../../kitchen_station/meshes/burner_coil.stl"/>
    <mesh name="cooking_pot_m" file="../../../../kitchen_station/meshes/cooking_pot.stl"/>
    <mesh name="stove_knob_m" file="../../../../kitchen_station/meshes/stove_knob.stl"/>
    <mesh name="spoon_holder_m" file="../../../../kitchen_station/stir/spoon_holder.stl"/>
    <mesh name="wooden_spoon_m" file="../../../../kitchen_station/stir/wooden_spoon.stl"/>

    <material name="mat_arm_cream" rgba="0.90 0.72 0.18 1"/>
    <material name="mat_servo_grey" rgba="0.24 0.26 0.29 1"/>
    <material name="mat_counter" rgba="0.62 0.58 0.52 1"/>
    <material name="mat_wall" rgba="0.36 0.40 0.46 1"/>
    <material name="mat_stove_white" rgba="0.88 0.87 0.84 1"/>
    <material name="mat_chrome" rgba="0.72 0.74 0.78 1" specular="0.9" shininess="0.9"/>
    <material name="mat_coil_on" rgba="0.72 0.18 0.06 1" emission="0.45"/>
    <material name="mat_coil_off" rgba="0.16 0.16 0.18 1"/>
    <material name="mat_pot_dark" rgba="0.13 0.13 0.15 1" specular="0.35"/>
    <material name="mat_foam" rgba="0.96 0.94 0.88 1"/>
    <material name="mat_ceramic" rgba="0.82 0.73 0.63 1"/>
    <material name="mat_wood" rgba="0.66 0.38 0.16 1"/>
    <material name="mat_collar" rgba="0.14 0.16 0.20 1"/>
    <material name="mat_knob" rgba="0.08 0.08 0.09 1"/>
    <texture name="skybox_grad" type="skybox" builtin="gradient" rgb1="0.24 0.28 0.34" rgb2="0.12 0.15 0.20" width="256" height="256"/>
  </asset>

  <worldbody>
    <light pos="0.15 -0.35 1.15" dir="0.05 0.25 -0.96" directional="true" diffuse="0.58 0.56 0.52"/>
    <light pos="-0.45 0.35 0.90" dir="0.45 -0.25 -0.85" directional="false" diffuse="0.25 0.26 0.29"/>

    <!-- External 3/4 view matching real SO-101 table-top camera (sees arm, spoon holder, spoon, stove, pot!) -->
    <camera name="external_cam" pos="0.05 -0.72 0.52" xyaxes="0.996 0.087 0 -0.044 0.500 0.865" fovy="52"/>
    <camera name="overhead_cam" pos="0.14 0.02 0.68" xyaxes="1 0 0 0 1 0" fovy="58"/>
    <camera name="side_cam" pos="0.08 -0.62 0.28" xyaxes="1 0 0 0 0.26 0.966" fovy="52"/>

    <!-- Kitchen backdrop & countertop slab (top surface z = 0.040 m matching Cyberwave) -->
    <geom name="countertop_visual" class="visual" type="box" pos="0.16 0.0 0.020" size="0.48 0.44 0.020" material="mat_counter"/>
    <geom name="countertop_col" class="collision" type="box" pos="0.16 0.0 0.020" size="0.48 0.44 0.020" mass="18.0" rgba="0.20 0.75 0.35 0.35"/>
    <geom name="backsplash_visual" class="visual" type="box" pos="0.58 0.0 0.280" size="0.015 0.48 0.260" material="mat_wall"/>

    <!-- Official SO-101 arm at (-0.220, 0.095, 0.000) facing +X -->
    <body name="base" pos="-0.22 0.095 0" quat="0.7071068 0 0 0.7071068">
      <inertial pos="0.020739 0.00204287 0.065966" mass="0.147" fullinertia="0.000136117 0.000114686 0.000130364 4.59787e-07 9.75275e-08 -4.97151e-06"/>
      <geom class="visual" type="mesh" pos="0.0206915 0.0221255 0.0300817" quat="0.707107 0.707107 7.85046e-16 8.68107e-16" mesh="base_motor_holder_so101_v1" material="mat_arm_cream"/>
      <geom class="visual" type="mesh" pos="0.0207909 0.0221255 0.0300817" quat="0.707107 0.707107 0 0" mesh="base_so101_v2" material="mat_arm_cream"/>
      <geom class="visual" type="mesh" pos="0.0207909 -0.0105745 0.0761817" quat="0.707107 -7.69919e-16 8.95976e-16 -0.707107" mesh="sts3215_03a_v1" material="mat_servo_grey"/>
      <geom class="visual" type="mesh" pos="0.0205915 0.0467435 0.0798817" quat="0.707107 0.707107 -3.34318e-15 5.1276e-15" mesh="waveshare_mounting_plate_so101_v2" material="mat_arm_cream"/>

      <body name="shoulder" pos="0.0207909 -0.0230745 0.0948817" quat="7.88629e-16 -0.707107 -0.707107 7.69003e-16">
        <joint axis="0 0 1" name="1" type="hinge" range="-1.9198621771937616 1.9198621771937634" class="sts3215"/>
        <inertial pos="-0.0307604 -1.66727e-05 -0.0252713" mass="0.100006" fullinertia="8.3759e-05 8.10403e-05 2.39783e-05 7.55525e-08 -1.16342e-06 1.54663e-07"/>
        <geom class="visual" type="mesh" pos="-0.0303992 0.000422241 -0.0417" quat="0.5 0.5 0.5 -0.5" mesh="sts3215_03a_v1" material="mat_servo_grey"/>
        <geom class="visual" type="mesh" pos="-0.0675992 -0.000177759 0.0158499" quat="0.5 0.5 -0.5 0.5" mesh="motor_holder_so101_base_v1" material="mat_arm_cream"/>
        <geom class="visual" type="mesh" pos="0.0122008 2.22413e-05 0.0464" quat="0.707107 -0.707107 0 0" mesh="rotation_pitch_so101_v1" material="mat_arm_cream"/>

        <body name="upper_arm" pos="-0.0303992 -0.0182778 -0.0542" quat="0.5 -0.5 -0.5 -0.5">
          <joint axis="0 0 1" name="2" type="hinge" range="-1.7453292519943269 1.7453292519943322" class="sts3215"/>
          <inertial pos="-0.0898471 -0.00838224 0.0184089" mass="0.103" fullinertia="4.08002e-05 0.000147318 0.000142487 -1.97819e-05 -4.03016e-08 8.97326e-09"/>
          <geom name="upper_arm_col" class="collision" type="capsule" fromto="0 0 0 -0.112 -0.028 0" size="0.016" mass="0.103" rgba="0.95 0.55 0.15 0.40"/>
          <geom class="visual" type="mesh" pos="-0.11257 -0.0155 0.0187" quat="4.31775e-16 -0.707107 0.707107 -2.94392e-16" mesh="sts3215_03a_v1" material="mat_servo_grey"/>
          <geom class="visual" type="mesh" pos="-0.065085 0.012 0.0182" quat="0 1 0 0" mesh="upper_arm_so101_v1" material="mat_arm_cream"/>

          <body name="lower_arm" pos="-0.11257 -0.028 2.46331e-16" quat="0.707107 -2.94392e-16 -3.85906e-16 0.707107">
            <joint axis="0 0 1" name="3" type="hinge" range="-1.7453292519943295 1.5707963267948966" class="sts3215"/>
            <inertial pos="-0.0980701 0.00324376 0.0182831" mass="0.104" fullinertia="2.87438e-05 0.000159844 0.00014529 7.41152e-06 1.26409e-06 -4.90188e-08"/>
            <geom name="lower_arm_col" class="collision" type="capsule" fromto="0 0 0 -0.135 0.005 0" size="0.015" mass="0.104" rgba="0.95 0.55 0.15 0.40"/>
            <geom class="visual" type="mesh" pos="-0.0648499 -0.032 0.0182" quat="0 1 0 0" mesh="under_arm_so101_v1" material="mat_arm_cream"/>
            <geom class="visual" type="mesh" pos="-0.0648499 -0.032 0.018" quat="3.3891e-16 -1 -1.9186e-15 6.33174e-16" mesh="motor_holder_so101_wrist_v1" material="mat_arm_cream"/>
            <geom class="visual" type="mesh" pos="-0.1224 0.0052 0.0187" quat="8.32667e-16 -1.56949e-15 -1 5.55112e-16" mesh="sts3215_03a_v1" material="mat_servo_grey"/>

            <body name="wrist" pos="-0.1349 0.0052 1.65232e-16" quat="0.707107 1.31614e-15 9.90601e-17 -0.707107">
              <joint axis="0 0 1" name="4" type="hinge" range="-1.6580627969561903 1.658062781833036" class="sts3215"/>
              <inertial pos="-0.000103312 -0.0386143 0.0281156" mass="0.079" fullinertia="3.68263e-05 2.5391e-05 2.1e-05 1.7893e-08 -5.28128e-08 3.6412e-06"/>
              <geom name="wrist_col" class="collision" type="capsule" fromto="0 0 0 0 -0.061 0.018" size="0.014" mass="0.079" rgba="0.95 0.55 0.15 0.40"/>
              <geom class="visual" type="mesh" pos="5.55112e-17 -0.0424 0.0306" quat="0.5 0.5 0.5 -0.5" mesh="sts3215_03a_no_horn_v1" material="mat_servo_grey"/>
              <geom class="visual" type="mesh" pos="0 -0.028 0.0181" quat="0.5 -0.5 -0.5 -0.5" mesh="wrist_roll_pitch_so101_v2" material="mat_arm_cream"/>

              <body name="gripper" pos="0 -0.0611 0.0181" quat="3.31663e-08 -3.31663e-08 -0.707107 -0.707107">
                <joint axis="0 0 1" name="5" type="hinge" range="-2.7925268969992407 2.7925267093826136" class="sts3215"/>
                <inertial pos="0.000213627 0.000245138 -0.025187" mass="0.087" fullinertia="2.75087e-05 4.33657e-05 3.45059e-05 -3.35241e-07 -5.7352e-06 -5.17847e-08"/>
                <geom class="visual" type="mesh" pos="0.0077 0.0001 -0.0234" quat="0.707107 -0.707107 6.48145e-15 1.58472e-15" mesh="sts3215_03a_v1" material="mat_servo_grey"/>
                <geom class="visual" type="mesh" pos="5.55112e-17 -0.000218214 0.000949706" quat="0 1 0 0" mesh="wrist_roll_follower_so101_v1" material="mat_arm_cream"/>
                <site name="gripper" group="4" pos="-0.0079 -0.000218121 -0.0981274" quat="0.5 -0.5 0.5 -0.5" size="0.004" rgba="0.95 0.25 0.25 0.35"/>
                <camera name="wrist_cam" pos="0.038 0.0 -0.022" quat="0.7071068 0 0 -0.7071068" fovy="58"/>
                <geom name="wrist_cam_col" class="collision" type="box" pos="0.038 0.0 -0.022" size="0.014 0.016 0.016" mass="0.015" rgba="0.95 0.55 0.15 0.35"/>
                <!-- High-friction fixed jaw pad matching SO-101 pinch zone -->
                <geom name="fixed_jaw_pad" class="pad" pos="-0.0185 -0.0002 -0.0981" size="0.0045 0.014 0.018" mass="0.005"/>

                <body name="moving_jaw_so101_v1" pos="0.0202 0.0188 -0.0234" quat="0.707107 0.707107 1.47485e-15 -6.52758e-15">
                  <joint axis="0 0 1" name="6" type="hinge" range="-0.17453292519943295 1.7453292519943295" class="sts3215"/>
                  <inertial pos="-0.00157495 -0.0300244 0.0192755" mass="0.012" fullinertia="6.61427e-06 1.89032e-06 5.28738e-06 -3.19807e-07 -5.90717e-09 -1.09945e-07"/>
                  <geom class="visual" type="mesh" pos="-5.55112e-17 -1.94746e-17 0.0189" quat="1 0 1.86338e-16 0" mesh="moving_jaw_so101_v1" material="mat_arm_cream"/>
                  <geom name="moving_jaw_pad" class="pad" pos="-0.0265 -0.0750 0.0190" size="0.0045 0.018 0.014" mass="0.005"/>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>

    <!-- Dual-Burner Hotplate Stove + Hollow Saucepan (Cyberwave z = +0.040 m) -->
    <body name="stove_chassis" pos="0.240 0.0 0.040">
      <geom name="chassis_visual" class="visual" type="mesh" pos="0 0 0.012" mesh="stove_chassis_m" material="mat_stove_white"/>
      <geom name="stove_col" class="collision" type="box" pos="0 0 0.035" size="0.100 0.190 0.035" mass="2.8" rgba="0.20 0.75 0.35 0.35"/>
      <geom name="drip_left_vis" class="visual" type="mesh" pos="0 -0.095 0.068" mesh="drip_bowl_m" material="mat_chrome"/>
      <geom name="coil_left_vis" class="visual" type="mesh" pos="0 -0.095 0.068" mesh="burner_coil_m" material="mat_coil_off"/>
      <geom name="drip_right_vis" class="visual" type="mesh" pos="0 0.095 0.068" mesh="drip_bowl_m" material="mat_chrome"/>
      <geom name="coil_right_vis" class="visual" type="mesh" pos="0 0.095 0.068" mesh="burner_coil_m" material="mat_coil_on"/>
      <geom name="knob_left_vis" class="visual" type="mesh" pos="-0.100 -0.095 0.040" mesh="stove_knob_m" material="mat_knob"/>
      <geom name="knob_right_vis" class="visual" type="mesh" pos="-0.100 0.095 0.040" mesh="stove_knob_m" material="mat_knob"/>

      <!-- Hollow saucepan at (0.240, 0.095, 0.120..0.205 world) -->
      <body name="pot" pos="0.0 0.095 0.080">
        <geom name="pot_visual" class="visual" type="mesh" mesh="cooking_pot_m" material="mat_pot_dark"/>
        <geom name="pot_handle_vis" class="visual" type="cylinder" pos="0 0.128 0.068" euler="1.42 0 0" size="0.011 0.0575" material="mat_knob"/>
        <geom name="pot_bottom_col" class="collision" type="cylinder" pos="0 0 0.004" size="0.072 0.004" mass="0.35" rgba="0.20 0.75 0.35 0.45"/>
{pot_walls}
        <site name="pot_center" group="4" pos="0 0 0.055" size="0.015" rgba="0.15 0.80 0.85 0.30"/>

        <!-- Rising milk/foam disk driven by ThermalFoamModel (non-colliding visual surface) -->
        <body name="foam_disk" pos="0 0 0.025" gravcomp="1">
          <inertial pos="0 0 0" mass="0.05" diaginertia="8e-5 8e-5 1.5e-4"/>
          <joint name="foam_height_joint" type="slide" axis="0 0 1" range="0.0 0.055" damping="2.0"/>
          <geom name="foam_visual" class="visual" type="cylinder" size="0.067 0.004" material="mat_foam"/>
        </body>
      </body>
    </body>

    <!-- Hollow Ceramic Spoon Holder at (0.020, -0.085, 0.040) -->
    <body name="spoon_holder" pos="0.020 -0.085 0.040">
      <geom name="holder_visual" class="visual" type="mesh" mesh="spoon_holder_m" material="mat_ceramic"/>
      <geom name="holder_bottom_col" class="collision" type="cylinder" pos="0 0 0.004" size="0.030 0.004" mass="0.18" rgba="0.20 0.75 0.35 0.45"/>
{holder_walls}
      <site name="holder_cup_site" group="4" pos="0 0 0.050" size="0.020" rgba="0.15 0.80 0.85 0.30"/>
    </body>

    <!-- Movable 6-DOF Wooden Spoon (freejoint!) standing upright inside holder cup -->
    <body name="wooden_spoon" pos="0.020 -0.085 0.049">
      <freejoint name="spoon_freejoint"/>
      <geom name="spoon_visual" class="visual" type="mesh" mesh="wooden_spoon_m" material="mat_wood"/>
      <geom name="spoon_collar_visual" class="visual" type="box" pos="0 0 0.170" size="0.0098 0.0073 0.0218" material="mat_collar"/>
      <!-- Physical primitive colliders matching bowl, shaft, and high-friction flat grip collar -->
      <geom name="spoon_bowl_col" class="collision" type="ellipsoid" pos="0 0 0.028" size="0.020 0.006 0.026" mass="0.015" rgba="0.95 0.55 0.15 0.45"/>
      <geom name="spoon_shaft_col" class="collision" type="capsule" fromto="0 0 0.048 0 0 0.232" size="0.0058" mass="0.017" rgba="0.95 0.55 0.15 0.45"/>
      <geom name="spoon_collar_col" class="pad" pos="0 0 0.170" size="0.009 0.0055 0.028" mass="0.006" rgba="0.90 0.80 0.15 0.55"/>
      <!-- Wide-spaced flanged end-stops (60 mm channel for 36 mm jaw pad -> ±12 mm height tolerance!) -->
      <geom name="spoon_flange_top_col" class="pad" pos="0 0 0.201" size="0.012 0.0095 0.003" mass="0.001" rgba="0.14 0.16 0.20 0.6"/>
      <geom name="spoon_flange_bot_col" class="pad" pos="0 0 0.139" size="0.012 0.0095 0.003" mass="0.001" rgba="0.14 0.16 0.20 0.6"/>
      <site name="spoon_collar_site" group="4" pos="0 0 0.170" size="0.012" rgba="0.95 0.25 0.25 0.35"/>
      <site name="spoon_tip_site" group="4" pos="0 0 0.018" size="0.010" rgba="0.15 0.80 0.85 0.35"/>
    </body>
  </worldbody>

  <contact>
    <exclude name="ex_gripper_jaw" body1="gripper" body2="moving_jaw_so101_v1"/>
    <exclude name="ex_base_upper" body1="base" body2="upper_arm"/>
    <exclude name="ex_upper_lower" body1="upper_arm" body2="lower_arm"/>
    <exclude name="ex_lower_wrist" body1="lower_arm" body2="wrist"/>
    <exclude name="ex_wrist_gripper" body1="wrist" body2="gripper"/>
  </contact>

  <actuator>
    <position class="sts3215" name="1" joint="1" inheritrange="1"/>
    <position class="sts3215" name="2" joint="2" inheritrange="1"/>
    <position class="sts3215" name="3" joint="3" inheritrange="1"/>
    <position class="sts3215" name="4" joint="4" inheritrange="1"/>
    <position class="sts3215" name="5" joint="5" inheritrange="1"/>
    <position class="sts3215" name="6" joint="6" inheritrange="1"/>
    <position name="foam_height_act" joint="foam_height_joint" kp="120.0" ctrlrange="0.0 0.055"/>
  </actuator>
</mujoco>
"""


def main() -> None:
    OUT_XML.parent.mkdir(parents=True, exist_ok=True)
    OUT_XML.write_text(build_xml(), encoding="utf-8")
    print(f"Wrote {OUT_XML}")


if __name__ == "__main__":
    main()
