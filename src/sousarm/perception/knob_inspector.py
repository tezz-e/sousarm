"""Visual stove-knob inspector: estimates knob shape, pointer angle, LED state, and ON/OFF.

Designed for the remote "Did I leave the gas on?" workflow:
- Uses OpenCV contour / ``cv2.minAreaRect`` principal-axis estimation + red LED
  detection on a front-on ``wrist_cam`` image of the stove panel (zero cloud credits).
- Parameterized by ``KnobProfile`` so non-standard stoves with different ``0``/OFF
  positions or knob shapes can be calibrated without changing code.
- Also provides a clean VLM/VLA JSON parser & prompt hook for open-world kitchens
  where markings ("OFF", flame icons) vary across appliances.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class KnobProfile:
    """Calibration describing a specific stove knob's shape & OFF (0) reference."""

    off_angle_deg: float = 90.0       # Image-space axis angle (0=horizontal, 90=vertical) when OFF
    on_angle_deg: float = 0.0         # Image-space axis angle at HIGH (for reference)
    on_angle_thresh_deg: float = 18.0 # Deviation from off_angle_deg treated as ON
    symmetric_fin: bool = True        # True for bar/fin knobs (0° == 180° visually)
    use_led: bool = False             # Real gas stoves rarely have LEDs; opt-in only
    led_red_thresh: float = 0.002     # Fraction of ROI pixels glowing red when use_led=True


@dataclass(frozen=True)
class KnobStateReading:
    is_on: bool
    pointer_axis_deg: float | None
    deviation_from_off_deg: float | None
    fin_aspect_ratio: float | None
    led_red_ratio: float
    confidence: float
    method: str
    reason: str
    box_points: tuple[tuple[int, int], ...] = ()


def _axial_diff_deg(a: float, b: float, symmetric: bool = True) -> float:
    """Shortest angular difference between two angles (mod 180° for symmetric fins)."""
    period = 180.0 if symmetric else 360.0
    diff = abs((a - b) % period)
    return min(diff, period - diff)


def _normalize_axis_deg(rect: tuple[tuple[float, float], tuple[float, float], float]) -> tuple[float, float]:
    """Return (major_axis_deg in [0, 180), aspect_ratio >= 1.0) from cv2.minAreaRect."""
    (_cx, _cy), (w, h), angle = rect
    if w < h:
        major_deg = (angle + 90.0) % 180.0
        aspect = h / max(w, 1e-6)
    else:
        major_deg = angle % 180.0
        aspect = w / max(h, 1e-6)
    return float(major_deg), float(aspect)


class KnobInspector:
    """Inspects a front-on stove knob image to verify whether the burner is ON or OFF."""

    def __init__(self, profile: KnobProfile | None = None) -> None:
        self.profile = profile or KnobProfile()

    def inspect(self, frame_bgr: np.ndarray, roi_xyxy: tuple[int, int, int, int] | None = None) -> KnobStateReading:
        h, w = frame_bgr.shape[:2]
        if roi_xyxy is not None:
            x1, y1, x2, y2 = roi_xyxy
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
        else:
            x1, y1, x2, y2 = 0, 0, w, h

        crop = frame_bgr[y1:y2, x1:x2]
        if crop.size == 0:
            return KnobStateReading(
                is_on=True,
                pointer_axis_deg=None,
                deviation_from_off_deg=None,
                fin_aspect_ratio=None,
                led_red_ratio=0.0,
                confidence=0.0,
                method="empty_crop",
                reason="empty_image_roi_assume_on_for_safety",
            )

        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

        # 1. Optional indicator LED detection (disabled by default; real gas stoves lack LEDs)
        red_mask = (((hue <= 12) | (hue >= 168)) & (sat >= 120) & (val >= 110))
        led_red_ratio = float(np.count_nonzero(red_mask)) / float(red_mask.size)
        led_on = self.profile.use_led and (led_red_ratio >= self.profile.led_red_thresh)

        # 2. Dark knob fin segmentation & principal-axis estimation
        # Ignore pure-black background void (gray < 12) so the charcoal knob fin
        # against the light stove panel is selected cleanly.
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        dark_mask = ((gray >= 12) & (gray < 72)).astype(np.uint8) * 255
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        dark_clean = cv2.morphologyEx(dark_mask, cv2.MORPH_OPEN, k)

        # Prefer an elongated protruding fin contour near the center of the crop
        contours, _ = cv2.findContours(dark_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best_rect = None
        best_axis = None
        best_aspect = 0.0
        best_score = 0.0
        ch, cw = crop.shape[:2]
        min_area = max(80.0, 0.005 * ch * cw)

        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < min_area:
                continue
            rect = cv2.minAreaRect(cnt)
            (rcx, rcy), _, _ = rect
            axis_deg, aspect = _normalize_axis_deg(rect)
            # Mild center weighting avoids edge/background artifacts
            dist_norm = math.hypot((rcx - cw / 2.0) / max(cw, 1.0), (rcy - ch / 2.0) / max(ch, 1.0))
            center_w = max(0.25, 1.0 - 1.2 * dist_norm)
            score = area * min(aspect, 4.0) * center_w
            if score > best_score:
                best_rect = rect
                best_axis = axis_deg
                best_aspect = aspect
                best_score = score

        pointer_on: bool | None = None
        dev_deg: float | None = None
        box_pts: tuple[tuple[int, int], ...] = ()
        if best_rect is not None and best_axis is not None:
            pts = cv2.boxPoints(best_rect)
            box_pts = tuple((int(round(p[0] + x1)), int(round(p[1] + y1))) for p in pts)
            dev_deg = _axial_diff_deg(best_axis, self.profile.off_angle_deg, symmetric=self.profile.symmetric_fin)
            if best_aspect >= 1.25:
                pointer_on = dev_deg >= self.profile.on_angle_thresh_deg

        # 3. Safety-first fusion: if EITHER pointer angle OR red LED says ON, flag ON
        if pointer_on is True and led_on:
            is_on, conf = True, 0.96
            reason = f"pointer_turned ({dev_deg:.1f}° from OFF) & led_on ({led_red_ratio*100:.2f}%)"
        elif pointer_on is True:
            is_on, conf = True, 0.85
            reason = f"pointer_turned ({dev_deg:.1f}° from OFF)"
        elif led_on:
            is_on, conf = True, 0.80
            reason = f"led_on ({led_red_ratio*100:.2f}%)"
        elif pointer_on is False:
            is_on, conf = False, 0.90
            reason = f"pointer_aligned_off ({dev_deg:.1f}° from OFF) & led_dark"
        else:
            is_on, conf = False, 0.55
            reason = "no_elongated_fin_detected_led_dark"

        return KnobStateReading(
            is_on=is_on,
            pointer_axis_deg=round(best_axis, 1) if best_axis is not None else None,
            deviation_from_off_deg=round(dev_deg, 1) if dev_deg is not None else None,
            fin_aspect_ratio=round(best_aspect, 2) if best_rect is not None else None,
            led_red_ratio=round(led_red_ratio, 5),
            confidence=round(conf, 2),
            method="opencv_min_area_rect+led",
            reason=reason,
            box_points=box_pts,
        )

    @staticmethod
    def build_vlm_prompt() -> str:
        """Structured prompt for VLM/VLA knob shape, pointer, and 0/OFF detection."""
        return (
            "Inspect this close-up image of a stove control knob. "
            "Identify: (1) knob shape ('fin', 'dial_dot', 'bar'), "
            "(2) pointer_axis_deg (0=horizontal, 90=vertical), "
            "(3) off_mark_detected (true/false if an 'OFF' or '0' label is visible), "
            "(4) is_on (true if knob is not pointing at OFF/0 or if indicator LED is lit), "
            "(5) confidence (0.0 to 1.0). "
            "Return ONLY valid JSON with those keys."
        )

    @staticmethod
    def parse_vlm_response(raw_text: str) -> KnobStateReading | None:
        """Parse a VLM/VLA JSON response into a KnobStateReading."""
        match = re.search(r"\{[\s\S]*\}", raw_text)
        if not match:
            return None
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
        if not isinstance(data, dict) or "is_on" not in data:
            return None
        return KnobStateReading(
            is_on=bool(data["is_on"]),
            pointer_axis_deg=float(data["pointer_axis_deg"]) if data.get("pointer_axis_deg") is not None else None,
            deviation_from_off_deg=None,
            fin_aspect_ratio=None,
            led_red_ratio=0.0,
            confidence=float(data.get("confidence", 0.75)),
            method="vlm_json",
            reason=f"shape={data.get('shape') or data.get('knob_shape') or 'unknown'}, off_mark={data.get('off_mark_detected', False)}",
        )

    def draw_overlay(self, frame_bgr: np.ndarray, reading: KnobStateReading) -> np.ndarray:
        """Annotate a stove-check snapshot with pointer box, angle, LED ratio, and ON/OFF banner."""
        vis = frame_bgr.copy()
        h, w = vis.shape[:2]
        color = (0, 0, 255) if reading.is_on else (0, 200, 0)
        if len(reading.box_points) == 4:
            cv2.polylines(vis, [np.array(reading.box_points, dtype=np.int32)], True, color, 2)
        status = "STOVE ON" if reading.is_on else "STOVE OFF"
        ang_txt = f"{reading.pointer_axis_deg:.0f}deg" if reading.pointer_axis_deg is not None else "n/a"
        cv2.rectangle(vis, (0, 0), (w, 34), (18, 22, 28), -1)
        cv2.putText(
            vis,
            f"{status} | axis={ang_txt} | LED={reading.led_red_ratio*100:.2f}% | {reading.confidence*100:.0f}%",
            (10, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )
        return vis


@dataclass(frozen=True)
class FlameCheckReading:
    """Result from peeking into the gap between the burner grate and pot bottom."""

    flame_detected: bool
    blue_flame_ratio: float
    orange_flame_ratio: float
    confidence: float
    method: str
    reason: str


class FlameInspector:
    """Detects live blue LPG or orange/red flame/glow under a cooking vessel.

    Works with NO LED assumption — designed for real gas stoves (Prestige, Judge,
    etc.) where the flame ring is directly visible between burner and pot bottom.
    """

    def __init__(self, blue_thresh: float = 0.008, orange_thresh: float = 0.015, check_blue: bool = True) -> None:
        self.blue_thresh = float(blue_thresh)
        self.orange_thresh = float(orange_thresh)
        self.check_blue = bool(check_blue)

    @staticmethod
    def tight_under_pot_roi(
        frame_bgr: np.ndarray,
        pot_bbox_xyxy: tuple[int, int, int, int] | None = None,
    ) -> tuple[int, int, int, int]:
        """Return a tight crop directly over the burner-to-pot gap.

        Excludes adjacent distractions (e.g., blue milk carton stripes beside the
        stove) so a single unified ``FlameInspector(check_blue=True)`` handles
        both blue/orange gas flames and red/orange electric coil glow.
        """
        h, w = frame_bgr.shape[:2]
        if pot_bbox_xyxy is not None:
            px1, py1, px2, py2 = pot_bbox_xyxy
            pw = max(1, px2 - px1)
            ph = max(1, py2 - py1)
            pad_x = int(round(pw * 0.05))
            # Band covering the lower/base gap directly beneath the pot
            y1 = max(0, int(round(py2 - ph * 0.25)))
            y2 = min(h, int(round(py2 + ph * 0.20)))
            x1 = max(0, px1 + pad_x)
            x2 = min(w, px2 - pad_x)
            if x2 > x1 and y2 > y1:
                return (x1, y1, x2, y2)
        # Default tight under-pot band for the wrist_cam flame-peek pose
        return (int(w * 0.40), int(h * 0.38), int(w * 0.70), int(h * 0.56))

    def inspect(self, frame_bgr: np.ndarray, roi_xyxy: tuple[int, int, int, int] | None = None) -> FlameCheckReading:
        h, w = frame_bgr.shape[:2]
        if roi_xyxy is not None:
            x1, y1, x2, y2 = max(0, roi_xyxy[0]), max(0, roi_xyxy[1]), min(w, roi_xyxy[2]), min(h, roi_xyxy[3])
            crop = frame_bgr[y1:y2, x1:x2]
        else:
            # Default to lower-middle band where the burner-to-pot gap sits
            crop = frame_bgr[int(h * 0.25):int(h * 0.85), int(w * 0.15):int(w * 0.85)]

        if crop.size == 0:
            return FlameCheckReading(
                flame_detected=True,
                blue_flame_ratio=0.0,
                orange_flame_ratio=0.0,
                confidence=0.0,
                method="empty_crop",
                reason="empty_roi_assume_flame_for_safety",
            )

        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        total = float(hue.size)

        # Blue LPG flame ring (vivid cyan-blue, high value) — skip when burner is electric coil
        blue_mask = (hue >= 92) & (hue <= 130) & (sat >= 100) & (val >= 110) if self.check_blue else np.zeros_like(hue, dtype=bool)
        # Orange/red flame tips or glowing electric coil
        orange_mask = ((hue <= 18) | (hue >= 165)) & (sat >= 120) & (val >= 130)

        blue_ratio = float(np.count_nonzero(blue_mask)) / total
        orange_ratio = float(np.count_nonzero(orange_mask)) / total
        detected = (self.check_blue and blue_ratio >= self.blue_thresh) or (orange_ratio >= self.orange_thresh)

        if blue_ratio >= self.blue_thresh and orange_ratio >= self.orange_thresh:
            conf, reason = 0.96, f"blue+orange_flame ({blue_ratio*100:.2f}%, {orange_ratio*100:.2f}%)"
        elif blue_ratio >= self.blue_thresh:
            conf, reason = 0.92, f"blue_gas_flame_visible ({blue_ratio*100:.2f}%)"
        elif orange_ratio >= self.orange_thresh:
            conf, reason = 0.88, f"orange_flame_or_coil_glow ({orange_ratio*100:.2f}%)"
        else:
            conf, reason = 0.90, "no_flame_or_glow_detected"

        return FlameCheckReading(
            flame_detected=detected,
            blue_flame_ratio=round(blue_ratio, 5),
            orange_flame_ratio=round(orange_ratio, 5),
            confidence=conf,
            method="opencv_flame_hsv",
            reason=reason,
        )

    @staticmethod
    def build_vlm_prompt() -> str:
        """Ask a VLM/VLA directly whether any burner flame OR glowing heating element is active."""
        return (
            "Look closely at the stove burner directly under or around the cooking pot (or on the burner plate). "
            "Set burner_active to true if you see ANY active heat source: a blue gas flame, an orange/yellow flame, "
            "OR a glowing red/orange electric/radiant/ceramic heating ring or coil. "
            "Return ONLY valid JSON with keys: "
            "burner_active (bool), heat_type ('gas_flame'|'glowing_element'|'none'), "
            "heat_color ('blue'|'red'|'orange'|'none'), confidence (0.0 to 1.0), reason (string)."
        )

    @staticmethod
    def parse_vlm_response(raw_text: str) -> FlameCheckReading | None:
        match = re.search(r"\{[\s\S]*\}", raw_text)
        if not match:
            return None
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
        if not isinstance(data, dict) or ("burner_active" not in data and "flame_detected" not in data):
            return None
        active = bool(data["burner_active"]) if "burner_active" in data else bool(data["flame_detected"])
        color = data.get("heat_color") or data.get("flame_color") or "unknown"
        htype = data.get("heat_type")
        prefix = f"type={htype}, color={color}" if htype else f"color={color}"
        return FlameCheckReading(
            flame_detected=active,
            blue_flame_ratio=0.0,
            orange_flame_ratio=0.0,
            confidence=float(data.get("confidence", 0.8)),
            method="vlm_flame_json",
            reason=f"{prefix}: {data.get('reason', '')}",
        )

    def draw_overlay(self, frame_bgr: np.ndarray, reading: FlameCheckReading) -> np.ndarray:
        vis = frame_bgr.copy()
        w = vis.shape[1]
        color = (0, 0, 255) if reading.flame_detected else (0, 200, 0)
        status = "FLAME ON" if reading.flame_detected else "NO FLAME"
        cv2.rectangle(vis, (0, 0), (w, 34), (18, 22, 28), -1)
        cv2.putText(
            vis,
            f"{status} | blue={reading.blue_flame_ratio*100:.2f}% orange={reading.orange_flame_ratio*100:.2f}%",
            (10, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            color,
            2,
            cv2.LINE_AA,
        )
        return vis


def check_foam_settling(
    before_ratio: float,
    after_ratio: float,
    breach_threshold: float = 0.30,
    min_drop: float = 0.04,
) -> tuple[bool, str]:
    """Post-shutoff check from q_watch: confirm milk foam dropped BELOW breach threshold."""
    delta = float(after_ratio) - float(before_ratio)
    settled = (float(after_ratio) < breach_threshold) and (delta <= -min_drop)
    if settled:
        return True, f"settled below {breach_threshold*100:.0f}% ({before_ratio*100:.1f}% -> {after_ratio*100:.1f}%)"
    return False, f"not below {breach_threshold*100:.0f}% ({before_ratio*100:.1f}% -> {after_ratio*100:.1f}%)"
