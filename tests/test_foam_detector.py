"""Unit tests for OpenCV pot-rim foam detector."""

from dataclasses import replace
import pathlib

import cv2
import numpy as np

from sousarm.config import FoamDetectorConfig
from sousarm.perception.foam_detector import FoamDetector, PotROI, detect_pot_roi


def _make_pot_frame(
    size: int = 320,
    pot_radius: int = 100,
    foam_outer_frac: float = 0.4,
    with_spoon: bool = False,
) -> np.ndarray:
    """Create synthetic top-down BGR pot frame."""
    frame = np.full((size, size, 3), (45, 45, 50), dtype=np.uint8)  # dark countertop
    cx = cy = size // 2
    # Dark steel interior
    yy, xx = np.ogrid[:size, :size]
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    frame[dist <= pot_radius] = (60, 62, 65)
    # White milk/starch foam disk
    foam_r = pot_radius * foam_outer_frac
    frame[dist <= foam_r] = (240, 242, 245)
    # Metallic outer rim ring
    frame[(dist > pot_radius) & (dist <= pot_radius + 6)] = (150, 150, 155)
    if with_spoon:
        # Warm wooden spoon handle crossing annular zone (BGR ≈ (45, 110, 175) -> HSV H~17, S~190)
        frame[cy - 10 : cy + 10, cx : cx + pot_radius + 30] = (45, 110, 175)
    return frame


def test_normal_simmer_no_breach():
    roi = PotROI(cx=160, cy=160, radius=100)
    det = FoamDetector(roi, FoamDetectorConfig())
    frame = _make_pot_frame(foam_outer_frac=0.50)
    r = det.analyze(frame)
    assert r.foam_ratio < 0.1
    assert not r.breach_raw
    assert not r.breach_debounced


def test_wooden_spoon_does_not_trigger_false_alarm():
    roi = PotROI(cx=160, cy=160, radius=100)
    det = FoamDetector(roi, FoamDetectorConfig())
    frame = _make_pot_frame(foam_outer_frac=0.50, with_spoon=True)
    for _ in range(10):
        r = det.analyze(frame)
    assert r.foam_ratio < 0.1
    assert not r.breach_debounced


def test_foam_breach_requires_debounce():
    roi = PotROI(cx=160, cy=160, radius=100)
    cfg = FoamDetectorConfig(debounce_frames=5, breach_ratio_threshold=0.78)
    det = FoamDetector(roi, cfg)
    breach_frame = _make_pot_frame(foam_outer_frac=0.98)

    for i in range(1, 5):
        r = det.analyze(breach_frame)
        assert r.breach_raw
        assert not r.breach_debounced
        assert r.consecutive_breach_frames == i

    r5 = det.analyze(breach_frame)
    assert r5.breach_debounced
    assert r5.consecutive_breach_frames == 5

    # Single clean frame resets debounce counter
    clean = _make_pot_frame(foam_outer_frac=0.4)
    r_reset = det.analyze(clean)
    assert not r_reset.breach_debounced
    assert r_reset.consecutive_breach_frames == 0


def test_detect_pot_roi_from_mask_and_bbox() -> None:
    from sousarm.perception.foam_detector import detect_pot_roi_from_bbox, detect_pot_roi_from_mask

    # Oblique side-view pot polygon (tall bbox: y in [100..280], x in [120..260])
    angles = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    xs = 190 + 70 * np.cos(angles)
    ys = 190 + 90 * np.sin(angles)
    poly = np.column_stack([xs, ys]).astype(np.float32)

    roi_m = detect_pot_roi_from_mask(poly, (360, 640, 3))
    assert roi_m is not None
    # Should anchor on the UPPER opening (cy < 190), not the pot belly center
    assert roi_m.cy < 190
    assert 40 <= roi_m.radius <= 90

    roi_b = detect_pot_roi_from_bbox((120, 100, 260, 280), (360, 640, 3))
    assert roi_b is not None
    assert roi_b.cx == 190
    assert roi_b.cy < 160


def test_detect_pot_roi_on_captured_watch_boil_settle() -> None:
    p_watch = pathlib.Path("artifacts/cloud_wrist_hybrid_rl/04_watch_pot.png")
    p_boil = pathlib.Path("artifacts/cloud_wrist_hybrid_rl/05_boil_detected.png")
    p_settle = pathlib.Path("artifacts/cloud_wrist_hybrid_rl/08_milk_settled.png")
    if not (p_watch.exists() and p_boil.exists() and p_settle.exists()):
        return
    f_watch = cv2.imread(str(p_watch))
    f_boil = cv2.imread(str(p_boil))
    f_settle = cv2.imread(str(p_settle))
    roi = detect_pot_roi(f_watch, rim_scale=1.25)
    assert roi is not None
    assert roi.radius_y is not None
    cfg = replace(FoamDetectorConfig(), foam_val_min=150, breach_ratio_threshold=0.40, debounce_frames=1)
    det = FoamDetector(roi, cfg)
    r_w = det.analyze(f_watch)
    r_b = det.analyze(f_boil)
    r_s = det.analyze(f_settle)
    assert r_b.foam_ratio >= r_w.foam_ratio + 0.15
    assert r_s.foam_ratio <= r_w.foam_ratio + 0.05
