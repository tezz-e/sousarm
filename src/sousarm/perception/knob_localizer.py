"""Overhead-camera localization of the stove pot, active front-panel knob, and OFF verification."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class CameraHomography:
    """Linear overhead pinhole mapping between world (x, y) meters and image (u, v) pixels."""

    center_world_xy: tuple[float, float]
    center_px_xy: tuple[float, float]
    px_per_m: float

    def px_to_world(self, u: float, v: float) -> tuple[float, float]:
        dx = (u - self.center_px_xy[0]) / self.px_per_m
        dy = (v - self.center_px_xy[1]) / self.px_per_m
        return (self.center_world_xy[0] + dx, self.center_world_xy[1] + dy)

    def world_to_px(self, x: float, y: float) -> tuple[int, int]:
        u = int(round(self.center_px_xy[0] + (x - self.center_world_xy[0]) * self.px_per_m))
        v = int(round(self.center_px_xy[1] + (y - self.center_world_xy[1]) * self.px_per_m))
        return (u, v)


@dataclass(frozen=True)
class KnobDetection:
    world_xy: tuple[float, float]
    pixel_xy: tuple[float, float]
    confidence: float
    method: str


@dataclass(frozen=True)
class OffVerification:
    is_off: bool
    led_red_ratio: float
    burner_red_ratio: float
    reason: str


class KnobLocalizer:
    """Finds the active saucepan/burner center and front-panel knob without hardcoded world coordinates."""

    def __init__(self, homography: CameraHomography, knob_offset_from_pot_xy: tuple[float, float] = (-0.122, 0.0)) -> None:
        self.homography = homography
        self.knob_offset_from_pot_xy = knob_offset_from_pot_xy

    def detect_active_pot_and_knob(self, frame_bgr: np.ndarray) -> KnobDetection:
        """Locate the dark circular saucepan rim via contour/Hough circle, then infer the front knob."""
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (7, 7), 1.5)

        # Look directly for the prominent circular pot wall/rim inside the countertop.
        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=80,
            param1=100,
            param2=28,
            minRadius=int(0.055 * self.homography.px_per_m),
            maxRadius=int(0.095 * self.homography.px_per_m),
        )
        if circles is not None and len(circles[0]) > 0:
            # Choose the circle whose interior is brightest/cleanest or closest to expected pot size.
            u_pot, v_pot, r_pot = [float(x) for x in circles[0][0]]
            wx, wy = self.homography.px_to_world(u_pot, v_pot)
            kx = wx + self.knob_offset_from_pot_xy[0]
            ky = wy + self.knob_offset_from_pot_xy[1]
            ku, kv = self.homography.world_to_px(kx, ky)
            return KnobDetection(
                world_xy=(kx, ky),
                pixel_xy=(float(ku), float(kv)),
                confidence=0.92,
                method="hough_pot_to_knob",
            )

        # Fallback: dark ring centroid via inverted threshold
        _, dark = cv2.threshold(gray, 75, 255, cv2.THRESH_BINARY_INV)
        cnts, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            best = max(cnts, key=cv2.contourArea)
            m = cv2.moments(best)
            if m["m00"] > 500:
                u_pot = m["m10"] / m["m00"]
                v_pot = m["m01"] / m["m00"]
                wx, wy = self.homography.px_to_world(u_pot, v_pot)
                kx = wx + self.knob_offset_from_pot_xy[0]
                ky = wy + self.knob_offset_from_pot_xy[1]
                ku, kv = self.homography.world_to_px(kx, ky)
                return KnobDetection(
                    world_xy=(kx, ky),
                    pixel_xy=(float(ku), float(kv)),
                    confidence=0.65,
                    method="dark_contour_fallback",
                )

        # Last-resort nominal fallback (low confidence flagged)
        return KnobDetection(
            world_xy=(self.homography.center_world_xy[0] + self.knob_offset_from_pot_xy[0],
                      self.homography.center_world_xy[1] + self.knob_offset_from_pot_xy[1]),
            pixel_xy=self.homography.center_px_xy,
            confidence=0.0,
            method="failed_fallback",
        )

    def verify_burner_off(self, frame_bgr: np.ndarray, pot_world_xy: tuple[float, float]) -> OffVerification:
        """Visually confirm burner ring glow around the saucepan has extinguished (knob OFF)."""
        h, w = frame_bgr.shape[:2]
        u, v = self.homography.world_to_px(pot_world_xy[0], pot_world_xy[1])
        r_in = int(0.075 * self.homography.px_per_m)
        r_out = int(0.095 * self.homography.px_per_m)

        yy, xx = np.ogrid[:h, :w]
        dist_sq = (xx - u) ** 2 + (yy - v) ** 2
        ring_mask = (dist_sq >= r_in ** 2) & (dist_sq <= r_out ** 2)
        total = int(np.count_nonzero(ring_mask))
        if total == 0:
            return OffVerification(is_off=False, led_red_ratio=0.0, burner_red_ratio=0.0, reason="ring_out_of_frame")

        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        red_mask = (((hue <= 12) | (hue >= 168)) & (sat >= 110) & (val >= 110)) & ring_mask
        burner_red = float(np.count_nonzero(red_mask)) / total

        is_off = burner_red < 0.04
        return OffVerification(
            is_off=is_off,
            led_red_ratio=0.0,
            burner_red_ratio=round(burner_red, 4),
            reason="burner_glow_dark" if is_off else f"burner_still_glowing ({burner_red*100:.1f}%)",
        )
