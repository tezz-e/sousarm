"""Vision-based detection, wrist-cam visual servoing, and camera re-dock alignment for SousArm101 stirring.

Uses a hybrid perception stack:
1. Open-vocabulary `YOLOE-11s` (`yoloe-11s-seg.pt`) first for real-world / textured kitchens
   (`"wooden spoon"`, `"spoon"`, `"spatula"`, `"cup"`, `"mug"`, `"cooking pot"`).
2. Deterministic HSV wood-shaft + charcoal-collar detector fallback for flat untextured
   simulation textures where YOLO ignores plain CAD primitives.
3. Closed-loop `wrist_cam` visual servoing: centers the charcoal grip collar in the upright
   `wrist_roll=+90°` wrist view before clamping jaws, compensating for cup/spoon shifts.
4. Camera-only re-docking: detects both the ceramic holder (`cup` via YOLOE-11s) and the
   held wooden spoon tip from `external_cam` — zero `data.site_xpos` ground-truth cheating!
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from sousarm.perception.wrist_scanner import project_pixel_to_plane

STIR_YOLOE_LABELS: tuple[str, ...] = (
    "wooden spoon",
    "spoon",
    "spatula",
    "utensil",
    "cup",
    "mug",
    "cooking pot",
    "saucepan",
)


@dataclass(frozen=True)
class SpoonDetection:
    """2D detection of a wooden spoon (and its dark grip collar)."""

    collar_px: tuple[float, float]
    tip_px: tuple[float, float] | None
    axis_angle_deg: float  # Image-space axis (90° = vertical upright)
    confidence: float
    source: str  # "yoloe", "hsv_wood_collar", or "yoloe+hsv_collar"
    bbox_xyxy: tuple[int, int, int, int] | None = None


@dataclass(frozen=True)
class HolderDetection:
    """2D detection of the ceramic spoon holder cup and its top rim center."""

    rim_center_px: tuple[float, float]
    bbox_xyxy: tuple[int, int, int, int]
    confidence: float
    source: str


def _detect_wood_and_collar_pixels(frame_bgr: np.ndarray, roi_xyxy: tuple[int, int, int, int] | None = None):
    h, w = frame_bgr.shape[:2]
    if roi_xyxy is not None:
        rx1, ry1, rx2, ry2 = max(0, roi_xyxy[0]), max(0, roi_xyxy[1]), min(w, roi_xyxy[2]), min(h, roi_xyxy[3])
    else:
        rx1, ry1, rx2, ry2 = 0, 0, w, h
    crop = frame_bgr[ry1:ry2, rx1:rx2]
    if crop.size == 0:
        return None, None, None, None

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    wood_mask = cv2.inRange(
        hsv,
        np.array((7, 105, 70), dtype=np.uint8),
        np.array((20, 255, 225), dtype=np.uint8),
    )
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    wood_mask = cv2.morphologyEx(wood_mask, cv2.MORPH_OPEN, k)
    wood_mask = cv2.morphologyEx(wood_mask, cv2.MORPH_CLOSE, k)
    cnts, _ = cv2.findContours(wood_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    pts_all = [c for c in cnts if cv2.contourArea(c) >= 18.0]
    if not pts_all:
        return None, None, None, None
    stacked = np.vstack(pts_all).reshape(-1, 2).astype(np.float32)
    stacked[:, 0] += rx1
    stacked[:, 1] += ry1
    return stacked, pts_all, (rx1, ry1, rx2, ry2), wood_mask


def detect_spoon_2d_hsv(frame_bgr: np.ndarray, roi_xyxy: tuple[int, int, int, int] | None = None) -> SpoonDetection | None:
    """Detect a warm-brown wooden spoon shaft & dark grip collar in BGR image space."""
    h, w = frame_bgr.shape[:2]
    stacked, pts_all, _, _ = _detect_wood_and_collar_pixels(frame_bgr, roi_xyxy=roi_xyxy)
    if stacked is None or len(stacked) < 10:
        return None

    [vx, vy, x0, y0] = cv2.fitLine(stacked, cv2.DIST_L2, 0, 0.01, 0.01).flatten()
    if vy > 0:
        vx, vy = -vx, -vy  # point upward in image (-Y)
    axis_deg = math.degrees(math.atan2(abs(vy), max(abs(vx), 1e-6)))

    proj = (stacked[:, 0] - x0) * vx + (stacked[:, 1] - y0) * vy
    p_lo, p_hi = float(proj.min()), float(proj.max())
    span = p_hi - p_lo
    if span < 18.0:
        return None

    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    collar_px: tuple[float, float] | None = None
    if len(pts_all) >= 2:
        x_min = max(0, int(stacked[:, 0].min()) - 8)
        x_max = min(w, int(stacked[:, 0].max()) + 8)
        y_min = max(0, int(stacked[:, 1].min()))
        y_max = min(h, int(stacked[:, 1].max()))
        sub_g = gray[y_min:y_max, x_min:x_max]
        sub_s = hsv[y_min:y_max, x_min:x_max, 1]
        dark_band = (sub_g >= 18) & (sub_g <= 78) & (sub_s <= 95)
        ys, xs = np.where(dark_band)
        if len(xs) >= 12:
            wx = xs.astype(np.float32) + x_min
            wy = ys.astype(np.float32) + y_min
            perp = np.abs((wx - x0) * (-vy) + (wy - y0) * vx)
            near = perp <= 10.0
            if np.count_nonzero(near) >= 10:
                collar_px = (float(np.median(wx[near])), float(np.median(wy[near])))

    if collar_px is None:
        c_proj = p_hi - 0.40 * span
        collar_px = (float(x0 + c_proj * vx), float(y0 + c_proj * vy))

    tip_px = (float(x0 + p_lo * vx), float(y0 + p_lo * vy))
    bbox = (
        int(stacked[:, 0].min()),
        int(stacked[:, 1].min()),
        int(stacked[:, 0].max()),
        int(stacked[:, 1].max()),
    )
    conf = min(0.95, 0.45 + 0.005 * span)
    return SpoonDetection(
        collar_px=collar_px,
        tip_px=tip_px,
        axis_angle_deg=round(axis_deg, 1),
        confidence=round(conf, 3),
        source="hsv_wood_collar",
        bbox_xyxy=bbox,
    )


def detect_wrist_collar_px(frame_bgr: np.ndarray) -> SpoonDetection | None:
    """Detect the dark charcoal grip collar between the left/right wooden shaft segments in `wrist_cam`.

    In the `wrist_roll = +90°` horizontal side-approach view, the spoon shaft runs
    horizontally across the lower-middle of `wrist_cam` with the charcoal grip collar
    centered right between the jaws.
    """
    h, w = frame_bgr.shape[:2]
    stacked, pts_all, _, _ = _detect_wood_and_collar_pixels(frame_bgr)
    if stacked is None or len(stacked) < 12:
        return None

    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    x_min = max(0, int(stacked[:, 0].min()) - 4)
    x_max = min(w, int(stacked[:, 0].max()) + 4)
    y_min = max(0, int(stacked[:, 1].min()) - 28)
    y_max = min(h, int(stacked[:, 1].max()) + 28)

    [vx, vy, x0, y0] = cv2.fitLine(stacked, cv2.DIST_L2, 0, 0.01, 0.01).flatten()
    if vx < 0:
        vx, vy = -vx, -vy
    axis_deg = math.degrees(math.atan2(abs(vy), max(abs(vx), 1e-6)))

    # In wrist_roll=+90° horizontal view, the charcoal collar sits cleanly in the gap between
    # the two brown wooden shaft segments (left & right blobs). Prefer that exact gap midpoint!
    collar_px: tuple[float, float] | None = None
    if len(pts_all) >= 2:
        blobs = []
        for c in pts_all:
            M = cv2.moments(c)
            if M["m00"] > 0:
                blobs.append((float(M["m10"] / M["m00"]), float(M["m01"] / M["m00"]), c))
        blobs.sort(key=lambda b: b[0])
        if len(blobs) >= 2:
            # Find largest horizontal gap between adjacent wood blobs (that's the dark collar!)
            best_gap = -1.0
            best_pair = None
            for i in range(len(blobs) - 1):
                c0_right = float(blobs[i][2][:, :, 0].max())
                c1_left = float(blobs[i + 1][2][:, :, 0].min())
                gap = c1_left - c0_right
                if gap > best_gap:
                    best_gap = gap
                    best_pair = (blobs[i], blobs[i + 1], c0_right, c1_left)
            if best_pair is not None and best_gap >= 20.0:
                b0, b1, r0, l1 = best_pair
                collar_px = (0.5 * (r0 + l1), 0.5 * (b0[1] + b1[1]))

    if collar_px is None:
        sub_g = gray[y_min:y_max, x_min:x_max]
        sub_s = hsv[y_min:y_max, x_min:x_max, 1]
        dark = (sub_g >= 18) & (sub_g <= 72) & (sub_s <= 85)
        ys, xs = np.where(dark)
        if len(xs) >= 40:
            wx = xs.astype(np.float32) + x_min
            wy = ys.astype(np.float32) + y_min
            perp = np.abs((wx - x0) * (-vy) + (wy - y0) * vx)
            near = perp <= 24.0
            if np.count_nonzero(near) >= 40:
                collar_px = (float(np.median(wx[near])), float(np.median(wy[near])))

    if collar_px is None:
        collar_px = (float(np.median(stacked[:, 0])), float(np.median(stacked[:, 1])))

    bbox = (
        int(stacked[:, 0].min()),
        int(stacked[:, 1].min()),
        int(stacked[:, 0].max()),
        int(stacked[:, 1].max()),
    )
    return SpoonDetection(
        collar_px=collar_px,
        tip_px=(float(stacked[:, 0].min()), float(stacked[:, 1].mean())),
        axis_angle_deg=round(axis_deg, 1),
        confidence=0.90,
        source="wrist_collar_cv",
        bbox_xyxy=bbox,
    )


def detect_held_spoon_tip_px(frame_bgr: np.ndarray, roi_xyxy: tuple[int, int, int, int] | None = None) -> tuple[float, float] | None:
    """Locate the lowest (bowl tip) pixel of the held wooden spoon in `external_cam`."""
    stacked, _, _, _ = _detect_wood_and_collar_pixels(frame_bgr, roi_xyxy=roi_xyxy)
    if stacked is None or len(stacked) < 10:
        return None
    # Bottom 12% of wood pixels correspond to the spoon bowl tip
    y_cut = float(np.percentile(stacked[:, 1], 88))
    tip_pts = stacked[stacked[:, 1] >= y_cut]
    if len(tip_pts) == 0:
        return None
    return (float(np.median(tip_pts[:, 0])), float(np.median(tip_pts[:, 1])))


def detect_overhead_spoon_bowl_px(
    frame_bgr: np.ndarray,
    roi_xyxy: tuple[int, int, int, int],
) -> tuple[float, float] | None:
    """Locate the wooden spoon bowl centroid in `overhead_cam` within an ROI around the cup."""
    stacked, _, _, _ = _detect_wood_and_collar_pixels(frame_bgr, roi_xyxy=roi_xyxy)
    if stacked is None or len(stacked) < 8:
        return None
    return (float(np.median(stacked[:, 0])), float(np.median(stacked[:, 1])))


def project_world_to_pixel(
    xyz: np.ndarray | tuple[float, float, float],
    cam_pos: np.ndarray,
    cam_mat: np.ndarray,
    width: int,
    height: int,
    fovy_deg: float,
) -> tuple[float, float] | None:
    """Project a 3D world point into MuJoCo camera pixel coordinates `(u, v)`."""
    p_cam = cam_mat.T @ (np.asarray(xyz, dtype=np.float64) - np.asarray(cam_pos, dtype=np.float64))
    if p_cam[2] >= -1e-4:
        return None
    f = 0.5 * height / math.tan(math.radians(fovy_deg) * 0.5)
    u = 0.5 * width + f * (p_cam[0] / (-p_cam[2]))
    v = 0.5 * height - f * (p_cam[1] / (-p_cam[2]))
    return (float(u), float(v))


def triangulate_two_views(
    px1: tuple[float, float],
    cam1_pos: np.ndarray,
    cam1_mat: np.ndarray,
    fovy1_deg: float,
    px2: tuple[float, float],
    cam2_pos: np.ndarray,
    cam2_mat: np.ndarray,
    fovy2_deg: float,
    width: int = 640,
    height: int = 480,
) -> np.ndarray | None:
    """Closest-point 3D triangulation of two MuJoCo camera pixel rays (zero depth assumption)."""

    def _ray(px: tuple[float, float], mat: np.ndarray, fovy: float) -> np.ndarray:
        f = 0.5 * height / math.tan(math.radians(fovy) * 0.5)
        d_cam = np.array([(px[0] - 0.5 * width) / f, (0.5 * height - px[1]) / f, -1.0], dtype=np.float64)
        d_w = mat @ d_cam
        n = float(np.linalg.norm(d_w))
        return d_w / max(n, 1e-9)

    p1 = np.asarray(cam1_pos, dtype=np.float64)
    p2 = np.asarray(cam2_pos, dtype=np.float64)
    d1 = _ray(px1, cam1_mat, fovy1_deg)
    d2 = _ray(px2, cam2_mat, fovy2_deg)
    w0 = p1 - p2
    b = float(np.dot(d1, d2))
    denom = 1.0 - b * b
    if abs(denom) < 1e-6:
        return None
    t1 = (b * float(np.dot(d2, w0)) - float(np.dot(d1, w0))) / denom
    t2 = (float(np.dot(d2, w0)) - b * float(np.dot(d1, w0))) / denom
    if t1 <= 0.0 or t2 <= 0.0:
        return None
    return 0.5 * ((p1 + t1 * d1) + (p2 + t2 * d2))


class HybridSpoonPerception:
    """Open-vocabulary `YOLOE-11s` detector with per-object HSV fallback for sim textures."""

    def __init__(self, weights: str = "yoloe-11s-seg.pt", conf: float = 0.14) -> None:
        self.weights = weights
        self.conf = float(conf)
        self._model = None
        self._available = False

    def _ensure_model(self) -> bool:
        if self._model is not None:
            return self._available
        try:
            from ultralytics import YOLOE

            m = YOLOE(self.weights)
            m.set_classes(list(STIR_YOLOE_LABELS), m.get_text_pe(list(STIR_YOLOE_LABELS)))
            self._model = m
            self._available = True
        except Exception:
            self._model = False
            self._available = False
        return self._available

    def _predict_boxes(self, frame_bgr: np.ndarray) -> list[tuple[str, float, tuple[int, int, int, int]]]:
        if not self._ensure_model():
            return []
        res = self._model.predict(frame_bgr, conf=self.conf, verbose=False)[0]
        out: list[tuple[str, float, tuple[int, int, int, int]]] = []
        if res.boxes is not None:
            for b in res.boxes:
                cls_idx = int(b.cls[0])
                lbl = STIR_YOLOE_LABELS[cls_idx] if cls_idx < len(STIR_YOLOE_LABELS) else "obj"
                c = float(b.conf[0])
                x1, y1, x2, y2 = [int(round(v)) for v in b.xyxy[0].tolist()]
                out.append((lbl, c, (x1, y1, x2, y2)))
        return out

    def detect_holder(self, frame_bgr: np.ndarray) -> HolderDetection | None:
        """Detect the upright ceramic spoon-holder cup (smaller foreground `cup`/`mug`)."""
        boxes = self._predict_boxes(frame_bgr)
        h, w = frame_bgr.shape[:2]
        cups = [b for b in boxes if b[0] in ("cup", "mug")]
        if cups:
            # Prefer the smaller lower-middle ceramic holder over the larger black cooking pot
            def _score(item):
                _, c, (x1, y1, x2, y2) = item
                area = max(1, (x2 - x1) * (y2 - y1))
                cy = 0.5 * (y1 + y2)
                return c * (cy / max(1, h)) / math.sqrt(area / float(h * w))

            _, best_c, (x1, y1, x2, y2) = max(cups, key=_score)
            rim_cx = 0.5 * (x1 + x2)
            rim_cy = y1 + 0.14 * (y2 - y1)
            return HolderDetection(
                rim_center_px=(float(rim_cx), float(rim_cy)),
                bbox_xyxy=(x1, y1, x2, y2),
                confidence=round(best_c, 3),
                source="yoloe",
            )
        return None

    def detect_spoon_and_collar(self, frame_bgr: np.ndarray) -> SpoonDetection | None:
        """Try `YOLOE-11s` spoon detection first, then crop/localize the grip collar."""
        boxes = self._predict_boxes(frame_bgr)
        spoon_boxes = [b for b in boxes if b[0] in ("wooden spoon", "spoon", "spatula", "utensil")]
        if spoon_boxes:
            _, best_c, (x1, y1, x2, y2) = max(spoon_boxes, key=lambda it: it[1])
            hsv_sub = detect_spoon_2d_hsv(frame_bgr, roi_xyxy=(x1 - 8, y1 - 8, x2 + 8, y2 + 8))
            if hsv_sub is not None:
                return SpoonDetection(
                    collar_px=hsv_sub.collar_px,
                    tip_px=hsv_sub.tip_px,
                    axis_angle_deg=hsv_sub.axis_angle_deg,
                    confidence=round(max(best_c, hsv_sub.confidence), 3),
                    source="yoloe+hsv_collar",
                    bbox_xyxy=(x1, y1, x2, y2),
                )
            cx = 0.5 * (x1 + x2)
            cy = y1 + 0.35 * (y2 - y1)
            return SpoonDetection(
                collar_px=(float(cx), float(cy)),
                tip_px=(float(cx), float(y2)),
                axis_angle_deg=90.0,
                confidence=round(best_c, 3),
                source="yoloe",
                bbox_xyxy=(x1, y1, x2, y2),
            )
        # Sim fallback: search above the YOLOE-detected holder cup first when available!
        holder = self.detect_holder(frame_bgr)
        roi = None
        if holder is not None:
            hx1, hy1, hx2, hy2 = holder.bbox_xyxy
            roi = (max(0, hx1 - 45), max(0, hy1 - 140), min(frame_bgr.shape[1], hx2 + 45), min(frame_bgr.shape[0], hy2))
        det = detect_spoon_2d_hsv(frame_bgr, roi_xyxy=roi)
        if det is not None and holder is not None:
            return SpoonDetection(
                collar_px=det.collar_px,
                tip_px=det.tip_px,
                axis_angle_deg=det.axis_angle_deg,
                confidence=det.confidence,
                source="yoloe_holder+hsv_collar",
                bbox_xyxy=det.bbox_xyxy,
            )
        return detect_spoon_2d_hsv(frame_bgr)


def estimate_collar_world_xyz(
    det: SpoonDetection,
    cam_pos: np.ndarray,
    cam_mat: np.ndarray,
    width: int,
    height: int,
    fovy_deg: float,
    collar_plane_z: float = 0.214,
) -> tuple[float, float, float] | None:
    """Project the detected 2D collar pixel onto the expected collar plane Z."""
    return project_pixel_to_plane(
        det.collar_px[0],
        det.collar_px[1],
        cam_pos,
        cam_mat,
        collar_plane_z,
        width,
        height,
        fovy_deg,
    )
