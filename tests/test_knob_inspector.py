"""Tests for KnobInspector: pointer orientation, red LED, non-standard profiles, and VLM parsing."""

from __future__ import annotations

import pathlib

import cv2
import numpy as np

from sousarm.perception.knob_inspector import KnobInspector, KnobProfile


def _make_knob_panel(fin_angle_deg: float, led_on: bool = False, size: int = 240) -> np.ndarray:
    img = np.full((size, size, 3), (235, 235, 232), dtype=np.uint8)
    cx, cy = size // 2, size // 2
    # Elongated dark protruding fin rotated at fin_angle_deg (0=horizontal, 90=vertical)
    rect = ((cx, cy), (88, 22), fin_angle_deg)
    box = np.int32(cv2.boxPoints(rect))
    cv2.fillConvexPoly(img, box, (22, 22, 25))
    if led_on:
        cv2.circle(img, (cx - 75, cy), 8, (25, 25, 230), -1)
    return img


def test_vertical_fin_dark_led_reads_off() -> None:
    insp = KnobInspector(KnobProfile(off_angle_deg=90.0))
    reading = insp.inspect(_make_knob_panel(90.0, led_on=False))
    assert not reading.is_on
    assert reading.deviation_from_off_deg is not None and reading.deviation_from_off_deg < 5.0


def test_horizontal_fin_reads_on() -> None:
    insp = KnobInspector(KnobProfile(off_angle_deg=90.0))
    reading = insp.inspect(_make_knob_panel(0.0, led_on=False))
    assert reading.is_on
    assert reading.deviation_from_off_deg is not None and reading.deviation_from_off_deg > 70.0


def test_diagonal_fin_reads_on() -> None:
    insp = KnobInspector(KnobProfile(off_angle_deg=90.0))
    reading = insp.inspect(_make_knob_panel(45.0, led_on=False))
    assert reading.is_on
    assert reading.deviation_from_off_deg is not None and abs(reading.deviation_from_off_deg - 45.0) < 8.0


def test_led_on_flags_on_even_if_fin_aligned_off() -> None:
    insp = KnobInspector(KnobProfile(off_angle_deg=90.0, use_led=True))
    reading = insp.inspect(_make_knob_panel(90.0, led_on=True))
    assert reading.is_on
    assert reading.led_red_ratio > 0.002


def test_led_ignored_by_default_for_real_gas_stoves() -> None:
    insp = KnobInspector(KnobProfile(off_angle_deg=90.0))  # use_led=False default
    reading = insp.inspect(_make_knob_panel(90.0, led_on=True))
    assert not reading.is_on


def test_flame_inspector_detects_blue_gas_flame_and_dark() -> None:
    from sousarm.perception.knob_inspector import FlameInspector, check_foam_settling

    fi = FlameInspector()
    dark = np.full((240, 320, 3), (30, 30, 32), dtype=np.uint8)
    assert not fi.inspect(dark).flame_detected

    with_blue = dark.copy()
    cv2.ellipse(with_blue, (160, 140), (65, 16), 0, 0, 360, (240, 140, 20), -1)
    r = fi.inspect(with_blue)
    assert r.flame_detected
    assert r.blue_flame_ratio > 0.01

    parsed = FlameInspector.parse_vlm_response('{"flame_detected": true, "flame_color": "blue", "confidence": 0.94, "reason": "blue ring under pot"}')
    assert parsed is not None and parsed.flame_detected and parsed.method == "vlm_flame_json"

    parsed_active = FlameInspector.parse_vlm_response(
        '{"burner_active": true, "heat_type": "glowing_element", "heat_color": "red", "confidence": 0.97, "reason": "red radiant ring under pot"}'
    )
    assert parsed_active is not None and parsed_active.flame_detected and "glowing_element" in parsed_active.reason

    settled, _ = check_foam_settling(before_ratio=0.51, after_ratio=0.22)
    assert settled
    still_high, _ = check_foam_settling(before_ratio=0.51, after_ratio=0.36)
    assert not still_high
    rising, _ = check_foam_settling(before_ratio=0.35, after_ratio=0.48)
    assert not rising


def test_flame_inspector_unified_tight_under_pot_crop() -> None:
    from sousarm.perception.knob_inspector import FlameInspector

    p = pathlib.Path("artifacts/cloud_wrist_hybrid_rl/07_flame_peek.png")
    if not p.exists():
        return
    img = cv2.imread(str(p))
    assert img is not None
    fi = FlameInspector()  # unified default: check_blue=True
    roi = FlameInspector.tight_under_pot_roi(img)
    r = fi.inspect(img, roi_xyxy=roi)
    assert not r.flame_detected
    assert r.blue_flame_ratio == 0.0
    assert r.orange_flame_ratio < 0.015

    # Synthetic blue gas flame placed inside the tight crop must still trigger
    with_gas = img.copy()
    x1, y1, x2, y2 = roi
    cv2.ellipse(with_gas, ((x1 + x2) // 2, (y1 + y2) // 2), (24, 8), 0, 0, 360, (240, 140, 20), -1)
    assert fi.inspect(with_gas, roi_xyxy=roi).flame_detected


def test_flame_peek_pose_geometry() -> None:
    from sousarm.perception.wrist_scanner import compute_flame_peek_pose

    peek = compute_flame_peek_pose(burner_xy=(0.240, 0.095), burner_top_z=0.120)
    # Low near-horizontal angle peeking between burner grate and pot bottom
    assert 0.0 <= peek.elevation_deg <= 15.0
    assert peek.cam_target_xyz[0] < 0.240


def test_non_standard_off_profile_supported() -> None:
    insp = KnobInspector(KnobProfile(off_angle_deg=45.0))
    assert not insp.inspect(_make_knob_panel(45.0, led_on=False)).is_on
    assert insp.inspect(_make_knob_panel(135.0, led_on=False)).is_on


def test_vlm_json_response_parser() -> None:
    raw = 'Here you go:\n```json\n{"shape": "fin", "pointer_axis_deg": 12.0, "off_mark_detected": true, "is_on": true, "confidence": 0.91}\n```'
    r = KnobInspector.parse_vlm_response(raw)
    assert r is not None
    assert r.is_on
    assert r.pointer_axis_deg == 12.0
    assert r.method == "vlm_json"


def test_runs_on_real_cyberwave_wrist_frame() -> None:
    p = pathlib.Path("artifacts/cloud_wrist_hybrid_rl/06_knob_off.png")
    if not p.exists():
        return
    img = cv2.imread(str(p))
    assert img is not None
    r = KnobInspector().inspect(img)
    assert r.pointer_axis_deg is not None
