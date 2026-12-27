"""Workspace geometry, safety bounds, perception, and thermal constants (meters, radians/deg)."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class WorkspaceConfig:
    """Countertop layout with SO-101 base at (0, 0, 0), all units in meters."""

    # SO-101 base placement in world frame (aligned with active knob/pot, facing +X)
    so101_base_xyz: tuple[float, float, float] = (-0.220, 0.095, 0.0)

    # Cooking pot on right burner of dual-burner hotplate stove
    pot_center_xy: tuple[float, float] = (0.240, 0.095)
    pot_outer_radius: float = 0.075  # Ø150 mm saucepan
    pot_inner_radius: float = 0.069
    pot_height: float = 0.085  # Sitting at z=0.080 -> rim at z=0.165
    z_clearance: float = 0.215  # Safe lateral transit height above pot rim
    stir_radius: float = 0.030
    stir_grip_x: float = 0.155  # Gripper holds spoon collar over front rim; tip reaches pot center
    stir_tip_z: float = 0.185

    # Front-panel rotary stove knob (facing -X directly toward SO-101, 0 deg = OFF, 90 deg = HIGH)
    knob_pos_xyz: tuple[float, float, float] = (0.118, 0.095, 0.040)
    knob_pre_xyz: tuple[float, float, float] = (0.068, 0.095, 0.055)
    knob_fin_thickness: float = 0.011
    knob_fin_width: float = 0.037
    knob_on_deg: float = 90.0
    knob_off_deg: float = 0.0

    # Ceramic spoon rest (hygiene dock left of stove, clear of heat)
    spoon_rest_xyz: tuple[float, float, float] = (0.045, -0.130, 0.065)
    spoon_above_xyz: tuple[float, float, float] = (0.045, -0.130, 0.160)

    # Overhead camera
    overhead_cam_xyz: tuple[float, float, float] = (0.240, 0.095, 0.680)

    # Countertop slab dimensions
    counter_size_xyz: tuple[float, float, float] = (0.72, 0.72, 0.04)


@dataclass(frozen=True)
class ThermalConfig:
    """Coupled thermal-fluid foam height state equation parameters."""

    h_min: float = 0.020  # Baseline liquid/foam height in pot (m)
    h_max: float = 0.110  # Boil-over rim threshold (m)
    k_heat: float = 0.0085  # Rise rate at full burner knob (m/s)
    k_dissipate: float = 0.0018  # Passive cooling decay rate (m/s)
    k_stir: float = 0.085  # Foam knock-down factor per (m/s) tip speed
    v_max: float = 0.12  # Clamped max effective stirring tip speed (m/s)


@dataclass(frozen=True)
class FoamDetectorConfig:
    """OpenCV annular rim foam segmentation settings."""

    annular_inner_frac: float = 0.75
    annular_outer_frac: float = 0.98
    foam_sat_max: int = 45
    foam_val_min: int = 200
    spoon_hue_low: int = 10
    spoon_hue_high: int = 25
    spoon_sat_min: int = 50
    breach_ratio_threshold: float = 0.78
    debounce_frames: int = 5


@dataclass(frozen=True)
class SafetyConfig:
    """Deterministic safety gate limits."""

    max_transit_deg_per_s: float = 90.0
    max_knob_deg_per_s: float = 30.0
    control_hz: float = 10.0
    stir_cycle_s: float = 25.0
    rest_cycle_s: float = 180.0
    emergency_retract_foam_ratio: float = 0.90
    # Exact limits from live Cyberwave catalog asset the-robot-studio/so101 (_1 .. _6)
    joint_limits_deg: dict[str, tuple[float, float]] = field(
        default_factory=lambda: {
            "shoulder_pan": (-110.0, 110.0),
            "shoulder_lift": (-100.0, 100.0),
            "elbow_flex": (-100.0, 90.0),
            "wrist_flex": (-95.0, 95.0),
            "wrist_roll": (-160.0, 160.0),
            "gripper": (-10.0, 100.0),
        }
    )


@dataclass(frozen=True)
class SousArmConfig:
    workspace: WorkspaceConfig = field(default_factory=WorkspaceConfig)
    thermal: ThermalConfig = field(default_factory=ThermalConfig)
    perception: FoamDetectorConfig = field(default_factory=FoamDetectorConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    so101_registry_id: str = "the-robot-studio/so101"
    cam_registry_id: str = "cyberwave/standard-cam"
