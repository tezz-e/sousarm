"""OpenCV overhead pot-rim foam detector with spoon hue masking and temporal debounce."""

from dataclasses import dataclass

import cv2
import numpy as np

from sousarm.config import FoamDetectorConfig


@dataclass(frozen=True)
class PotROI:
    cx: int
    cy: int
    radius: int
    radius_y: int | None = None
    angle_deg: float = 0.0


def detect_pot_roi_from_mask(
    mask_polygon: np.ndarray,
    frame_shape: tuple[int, ...],
    rim_scale: float = 0.92,
) -> PotROI | None:
    """Fit a pot-rim ``PotROI`` directly from a YOLOE/SAM ``cooking_pot`` mask.

    Works on stainless steel, ceramic, enamel, or dark cast-iron pots under any
    lighting — zero fixed HSV brightness/color assumptions. Uses the upper
    opening band when the pot is viewed obliquely from the side so the ellipse
    hugs the rim rather than the vertical sidewall.
    """
    pts = np.asarray(mask_polygon, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] < 5 or pts.shape[1] != 2:
        return None
    h, w = frame_shape[:2]
    x, y, bw, bh = cv2.boundingRect(pts)
    if bw < 16 or bh < 16:
        return None

    # For oblique side views (tall bbox), anchor a horizontal opening ellipse at
    # the top of the pot mask (fitEllipse on a partial arc reconstructs the full
    # belly center instead of the upper rim!). For top-down views use fitEllipse.
    if bh > bw * 0.72:
        top_pts = pts[pts[:, 1] <= (y + bh * 0.45)]
        if top_pts.shape[0] >= 3:
            tx_min, tx_max = float(top_pts[:, 0].min()), float(top_pts[:, 0].max())
            # Ignore a narrow protruding handle if it stretches past the rim body
            cx = float(np.median(top_pts[:, 0]))
            rx_raw = min(bw * 0.5, max(8.0, (tx_max - tx_min) * 0.5))
        else:
            cx = x + bw * 0.5
            rx_raw = bw * 0.46
        rx = max(8, min(w, int(round(rx_raw * rim_scale))))
        ry = max(8, min(h, int(round(min(rx_raw * 0.48, bh * 0.30) * rim_scale))))
        cy = y + ry * 1.15
        return PotROI(
            cx=max(0, min(w - 1, int(round(cx)))),
            cy=max(0, min(h - 1, int(round(cy)))),
            radius=rx,
            radius_y=ry,
            angle_deg=0.0,
        )

    # Top-down view: fit full ellipse directly to the pot mask convex hull
    hull = cv2.convexHull(pts.astype(np.float32))
    if len(hull) < 5:
        return detect_pot_roi_from_bbox((x, y, x + bw, y + bh), frame_shape, rim_scale=rim_scale)
    (cx, cy), (ma, mi), ang = cv2.fitEllipse(hull)
    rx = max(8, min(w, int(round(ma * 0.5 * rim_scale))))
    ry = max(8, min(h, int(round(mi * 0.5 * rim_scale))))
    return PotROI(
        cx=max(0, min(w - 1, int(round(cx)))),
        cy=max(0, min(h - 1, int(round(cy)))),
        radius=rx,
        radius_y=ry,
        angle_deg=float(ang),
    )


def detect_pot_roi_from_bbox(
    xyxy: tuple[int, int, int, int],
    frame_shape: tuple[int, ...],
    rim_scale: float = 0.90,
) -> PotROI | None:
    """Fallback elliptical rim ROI from a ``cooking_pot`` bounding box."""
    x1, y1, x2, y2 = xyxy
    h, w = frame_shape[:2]
    bw, bh = max(0, x2 - x1), max(0, y2 - y1)
    if bw < 16 or bh < 16:
        return None
    cx = (x1 + x2) * 0.5
    if bh > bw * 0.72:
        ry = max(8, int(round(bw * 0.24 * rim_scale)))
        cy = y1 + ry * 1.1
    else:
        ry = max(8, int(round(bh * 0.45 * rim_scale)))
        cy = (y1 + y2) * 0.5
    rx = max(8, int(round(bw * 0.45 * rim_scale)))
    return PotROI(
        cx=max(0, min(w - 1, int(round(cx)))),
        cy=max(0, min(h - 1, int(round(cy)))),
        radius=rx,
        radius_y=ry,
        angle_deg=0.0,
    )


def detect_pot_roi(
    frame_bgr: np.ndarray,
    fallback_norm: tuple[float, float, float] | None = None,
    rim_scale: float = 1.25,
) -> PotROI | None:
    """Dynamically detect the pot-rim ROI from a wrist-camera or overhead frame.

    Finds the largest bright low-saturation interior (milk/foam surface) that is
    surrounded by a dark pot wall/rim and does not touch the image border (which
    rejects robot links and background walls). Falls back to ``fallback_norm``
    ``(cx_frac, cy_frac, r_frac)`` only if no valid pot interior is found.
    """
    h, w = frame_bgr.shape[:2]
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    bright = ((hsv[:, :, 1] < 50) & (hsv[:, :, 2] >= 145)).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, k)
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, k)

    dark = (hsv[:, :, 2] <= 50).astype(np.uint8) * 255
    dark_dil = cv2.dilate(dark, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))

    contours, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best: PotROI | None = None
    best_score = 0.0
    min_area = 0.015 * h * w

    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < min_area or len(cnt) < 5:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        if x <= 2 or y <= 2 or (x + bw) >= (w - 2) or (y + bh) >= (h - 2):
            continue
        edge_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(edge_mask, [cnt], -1, 255, 6)
        border_px = max(1, int(np.count_nonzero(edge_mask)))
        dark_border = float(np.count_nonzero(edge_mask & dark_dil)) / border_px
        if dark_border < 0.35:
            continue
        perim = max(1.0, float(cv2.arcLength(cnt, True)))
        circ = 4.0 * float(np.pi) * area / (perim * perim)
        (cx, cy), (ma, mi), ang = cv2.fitEllipse(cnt)
        # Reject elongated robot links or huge background blobs
        aspect = max(ma, mi) / max(1.0, min(ma, mi))
        if aspect > 3.5 or (max(ma, mi) * 0.5 * rim_scale) > min(h, w) * 0.45:
            continue
        score = area * dark_border * min(1.0, circ + 0.2)
        if score > best_score:
            best_score = score
            # Keep OpenCV fitEllipse's (width, height, angle) pairing intact.
            # Expand slightly from the detected liquid edge toward the pot rim.
            rx = max(8, int(round(ma * 0.5 * rim_scale)))
            ry = max(8, int(round(mi * 0.5 * rim_scale)))
            best = PotROI(cx=int(round(cx)), cy=int(round(cy)), radius=rx, radius_y=ry, angle_deg=float(ang))

    if best is not None:
        return best
    if fallback_norm is not None:
        fx, fy, fr = fallback_norm
        return PotROI(cx=int(w * fx), cy=int(h * fy), radius=int(min(h, w) * fr))
    return None


@dataclass(frozen=True)
class FoamReading:
    foam_ratio: float
    breach_raw: bool
    breach_debounced: bool
    consecutive_breach_frames: int
    valid_pixels: int
    foam_pixels: int


class FoamDetector:
    """Detects rising white milk/starch foam inside the annular pot-rim danger zone."""

    def __init__(self, roi: PotROI, config: FoamDetectorConfig | None = None) -> None:
        self.roi = roi
        self.cfg = config or FoamDetectorConfig()
        self._consecutive = 0
        self._cached_shape: tuple[int, int] | None = None
        self._annular_mask: np.ndarray | None = None

    def reset(self) -> None:
        self._consecutive = 0

    def _get_annular_mask(self, h: int, w: int) -> np.ndarray:
        if self._cached_shape == (h, w) and self._annular_mask is not None:
            return self._annular_mask
        if self.roi.radius_y is not None and self.roi.radius_y > 0 and self.roi.radius_y != self.roi.radius:
            ang = float(np.deg2rad(self.roi.angle_deg))
            cos_a, sin_a = float(np.cos(ang)), float(np.sin(ang))
            yy, xx = np.ogrid[:h, :w]
            dx = xx - self.roi.cx
            dy = yy - self.roi.cy
            xr = dx * cos_a + dy * sin_a
            yr = -dx * sin_a + dy * cos_a
            rx = max(float(self.roi.radius), 1.0)
            ry = max(float(self.roi.radius_y), 1.0)
            norm_r_sq = (xr / rx) ** 2 + (yr / ry) ** 2
            mask = (norm_r_sq >= self.cfg.annular_inner_frac ** 2) & (norm_r_sq <= self.cfg.annular_outer_frac ** 2)
        else:
            yy, xx = np.ogrid[:h, :w]
            dist_sq = (xx - self.roi.cx) ** 2 + (yy - self.roi.cy) ** 2
            r_in = self.roi.radius * self.cfg.annular_inner_frac
            r_out = self.roi.radius * self.cfg.annular_outer_frac
            mask = (dist_sq >= r_in ** 2) & (dist_sq <= r_out ** 2)
        self._cached_shape = (h, w)
        self._annular_mask = mask
        return mask

    def analyze(self, frame_bgr: np.ndarray) -> FoamReading:
        h, w = frame_bgr.shape[:2]
        annular = self._get_annular_mask(h, w)
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

        # Exclude warm wooden spoon hues so stirring never triggers a false boil-over alarm.
        spoon_mask = (
            (hue >= self.cfg.spoon_hue_low)
            & (hue <= self.cfg.spoon_hue_high)
            & (sat >= self.cfg.spoon_sat_min)
        )
        valid_mask = annular & (~spoon_mask)
        valid_pixels = int(np.count_nonzero(valid_mask))

        if valid_pixels == 0:
            foam_pixels = 0
            ratio = 0.0
        else:
            foam_mask = (sat < self.cfg.foam_sat_max) & (val > self.cfg.foam_val_min) & valid_mask
            foam_pixels = int(np.count_nonzero(foam_mask))
            ratio = foam_pixels / valid_pixels

        breach_raw = ratio >= self.cfg.breach_ratio_threshold
        if breach_raw:
            self._consecutive += 1
        else:
            self._consecutive = 0

        return FoamReading(
            foam_ratio=ratio,
            breach_raw=breach_raw,
            breach_debounced=self._consecutive >= self.cfg.debounce_frames,
            consecutive_breach_frames=self._consecutive,
            valid_pixels=valid_pixels,
            foam_pixels=foam_pixels,
        )

    def draw_overlay(self, frame_bgr: np.ndarray, reading: FoamReading) -> np.ndarray:
        """Annotate frame with pot ROI, annular zone, and live foam ratio telemetry."""
        vis = frame_bgr.copy()
        color = (0, 0, 255) if reading.breach_debounced else ((0, 165, 255) if reading.breach_raw else (0, 220, 0))
        if self.roi.radius_y is not None and self.roi.radius_y > 0 and self.roi.radius_y != self.roi.radius:
            axes_out = (int(self.roi.radius * self.cfg.annular_outer_frac), int(self.roi.radius_y * self.cfg.annular_outer_frac))
            axes_in = (int(self.roi.radius * self.cfg.annular_inner_frac), int(self.roi.radius_y * self.cfg.annular_inner_frac))
            cv2.ellipse(vis, (self.roi.cx, self.roi.cy), axes_out, self.roi.angle_deg, 0, 360, color, 2)
            cv2.ellipse(vis, (self.roi.cx, self.roi.cy), axes_in, self.roi.angle_deg, 0, 360, (200, 200, 200), 1)
        else:
            cv2.circle(vis, (self.roi.cx, self.roi.cy), int(self.roi.radius * self.cfg.annular_outer_frac), color, 2)
            cv2.circle(vis, (self.roi.cx, self.roi.cy), int(self.roi.radius * self.cfg.annular_inner_frac), (200, 200, 200), 1)
        status = "BOIL-OVER!" if reading.breach_debounced else f"DEBOUNCE {reading.consecutive_breach_frames}/{self.cfg.debounce_frames}"
        cv2.putText(
            vis,
            f"FOAM: {reading.foam_ratio * 100:5.1f}% | {status}",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
            cv2.LINE_AA,
        )
        return vis
