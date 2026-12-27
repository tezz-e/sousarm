"""Unit tests for overhead camera knob localization and post-turn burner-OFF verification."""

import cv2
import numpy as np

from sousarm.perception.knob_localizer import CameraHomography, KnobLocalizer


def _render_shifted_stove_frame(pot_dx: float = 0.0, pot_dy: float = 0.0, burner_on: bool = True, size: int = 420) -> np.ndarray:
    hom = CameraHomography(center_world_xy=(0.240, 0.095), center_px_xy=(size / 2, size / 2), px_per_m=1500.0)
    frame = np.full((size, size, 3), (235, 235, 230), dtype=np.uint8)
    u, v = hom.world_to_px(0.240 + pot_dx, 0.095 + pot_dy)
    r_pot = int(0.075 * hom.px_per_m)
    # Chrome drip bowl + glowing or dark ring
    cv2.circle(frame, (u, v), r_pot + 18, (195, 200, 205), -1)
    ring_col = (35, 55, 225) if burner_on else (55, 55, 60)
    cv2.circle(frame, (u, v), r_pot + 11, ring_col, 8)
    # Dark saucepan + white milk foam inside
    cv2.circle(frame, (u, v), r_pot, (32, 32, 36), -1)
    cv2.circle(frame, (u, v), int(r_pot * 0.72), (242, 244, 246), -1)
    return frame


def test_localizes_shifted_stove_knob_within_3mm():
    hom = CameraHomography(center_world_xy=(0.240, 0.095), center_px_xy=(210, 210), px_per_m=1500.0)
    loc = KnobLocalizer(hom, knob_offset_from_pot_xy=(-0.122, 0.0))

    for dx, dy in [(0.0, 0.0), (0.030, -0.025), (-0.035, 0.030), (0.020, 0.035)]:
        frame = _render_shifted_stove_frame(pot_dx=dx, pot_dy=dy, burner_on=True)
        det = loc.detect_active_pot_and_knob(frame)
        expected_x = 0.240 + dx - 0.122
        expected_y = 0.095 + dy
        err_m = float(np.hypot(det.world_xy[0] - expected_x, det.world_xy[1] - expected_y))
        assert err_m < 0.004, f"Offset ({dx},{dy}) localization error {err_m*1000:.2f} mm (method={det.method})"
        assert det.confidence >= 0.65


def test_verify_burner_off_distinguishes_glow_and_dark():
    hom = CameraHomography(center_world_xy=(0.240, 0.095), center_px_xy=(210, 210), px_per_m=1500.0)
    loc = KnobLocalizer(hom)

    on_frame = _render_shifted_stove_frame(burner_on=True)
    off_frame = _render_shifted_stove_frame(burner_on=False)

    v_on = loc.verify_burner_off(on_frame, (0.240, 0.095))
    v_off = loc.verify_burner_off(off_frame, (0.240, 0.095))

    assert not v_on.is_off
    assert v_on.burner_red_ratio > 0.20
    assert v_off.is_off
    assert v_off.burner_red_ratio < 0.01
