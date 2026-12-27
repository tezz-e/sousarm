"""Active-vision wrist-camera scanner and base-frame scene memory for SousArm101.

Because the wrist camera has a narrow FOV and loses sight of the pot when the
arm approaches the stove knob, SousArm101 operates in two stages:
1. Scan & Map: sweep safe wrist-tilted poses, detect surroundings (stove, pot,
   knob, milk carton, spice jar) via a pluggable detector (Cyberwave open-vocab
   ``yoloe-26``, ``gemini-25-flash`` VLM, or fast offline ``HsvSimDetector``),
   and project detections into world/base XYZ via MuJoCo camera FK + ray-plane
   intersection.
2. Monitor & Act: recall memorized pot vantage for deterministic OpenCV
   boil-over monitoring, then recall memorized knob pose to hand off to the
   learned wrist-camera knob-shutoff policy.
"""

from __future__ import annotations

import base64
import json
import math
import re
from dataclasses import dataclass, field
from typing import Protocol

import cv2
import numpy as np


DEFAULT_LABELS: tuple[str, ...] = (
    "milk carton",
    "spice jar",
    "cooking pot",
    "saucepan",
    "boiling milk pot",
    "stove knob",
    "burner coil",
)

DEFAULT_PLANE_Z_M: dict[str, float] = {
    "milk carton": 0.14,
    "milk_carton": 0.14,
    "spice jar": 0.084,
    "spice_jar": 0.084,
    "cooking pot": 0.140,
    "cooking_pot": 0.140,
    "saucepan": 0.140,
    "boiling milk pot": 0.140,
    "boiling_milk_pot": 0.140,
    "metal pot": 0.140,
    "metal_pot": 0.140,
    "pot": 0.140,
    "stove knob": 0.040,
    "stove_knob": 0.040,
    "burner coil": 0.082,
    "burner_coil": 0.082,
    "stove": 0.055,
}

POT_LABELS: frozenset[str] = frozenset({
    "cooking_pot",
    "saucepan",
    "boiling_milk_pot",
    "metal_pot",
    "pot",
})


def select_primary_pot(
    boxes: list[DetectedBox],
    frame_shape: tuple[int, ...],
) -> DetectedBox | None:
    """Pick the active foreground pot, preferring full uncropped central vessels.

    Scoring by ``confidence * sqrt(area_frac) * border_penalty`` avoids locking
    onto tiny or edge-clipped background clutter (e.g., a tray at the frame edge).
    """
    h, w = frame_shape[:2]
    total_area = float(max(1, h * w))
    cands = [b for b in boxes if b.label in POT_LABELS]
    if not cands:
        return None

    def _score(b: DetectedBox) -> float:
        if b.xyxy is None:
            return b.confidence * 0.25
        x1, y1, x2, y2 = b.xyxy
        area_frac = float(max(1, (x2 - x1) * (y2 - y1))) / total_area
        touches_edge = (x1 <= 4) or (y1 <= 4) or (x2 >= w - 4) or (y2 >= h - 4)
        edge_pen = 0.45 if touches_edge else 1.0
        # Penalize elongated narrow strips along borders
        return b.confidence * math.sqrt(area_frac) * edge_pen

    return max(cands, key=_score)

# Verified Cyberwave catalog model IDs
CYBERWAVE_YOLOE_SMALL = "ultralytics/models/yoloe-26-small-text-visual"
CYBERWAVE_GEMINI_FLASH = "google/models/gemini-25-flash"


@dataclass(frozen=True)
class DetectedBox:
    """2D image-space detection returned by any ObjectDetector backend."""

    label: str
    cx_px: float
    cy_px: float
    confidence: float
    plane_z_m: float = 0.040
    xyxy: tuple[int, int, int, int] | None = None
    mask_polygon: np.ndarray | None = None


class ObjectDetector(Protocol):
    """Pluggable 2D object detector interface for WristScanner."""

    def detect(self, frame_bgr: np.ndarray) -> list[DetectedBox]: ...


@dataclass(frozen=True)
class SceneObjectEstimate:
    """Single object localized in world/base coordinates from wrist-cam view."""

    label: str
    world_xyz: tuple[float, float, float]
    confidence: float
    seen_from_pose: str


@dataclass
class SceneMemory:
    """Persistent map of kitchen objects remembered across wrist sweeps."""

    objects: dict[str, SceneObjectEstimate] = field(default_factory=dict)

    def update(self, est: SceneObjectEstimate) -> None:
        prev = self.objects.get(est.label)
        if prev is None or est.confidence >= prev.confidence:
            self.objects[est.label] = est

    def get_xyz(self, label: str) -> tuple[float, float, float] | None:
        est = self.objects.get(label)
        return est.world_xyz if est is not None else None

    def summary(self) -> dict[str, list[float]]:
        return {k: [round(v, 4) for v in est.world_xyz] for k, est in self.objects.items()}


def focal_length_px(height: int, fovy_deg: float = 58.0) -> float:
    """Compute pinhole focal length in pixels from image height and vertical FOV."""
    return (height / 2.0) / math.tan(math.radians(fovy_deg) / 2.0)


def project_world_to_pixel(
    world_xyz: np.ndarray | tuple[float, float, float],
    cam_pos: np.ndarray,
    cam_mat: np.ndarray,
    width: int,
    height: int,
    fovy_deg: float = 58.0,
) -> tuple[float, float, float] | None:
    """Project a 3D world point into MuJoCo camera pixels (u, v, depth_m).

    MuJoCo camera local axes: +X right, +Y up, -Z forward (optical axis).
    Returns None if the point is behind the camera.
    """
    p_cam = cam_mat.T @ (np.asarray(world_xyz, dtype=float) - np.asarray(cam_pos, dtype=float))
    depth = -float(p_cam[2])
    if depth <= 0.02:
        return None
    f = focal_length_px(height, fovy_deg)
    u = (width / 2.0) + f * (float(p_cam[0]) / depth)
    v = (height / 2.0) - f * (float(p_cam[1]) / depth)
    return (u, v, depth)


def project_pixel_to_plane(
    u: float,
    v: float,
    cam_pos: np.ndarray,
    cam_mat: np.ndarray,
    plane_z: float,
    width: int,
    height: int,
    fovy_deg: float = 58.0,
) -> tuple[float, float, float] | None:
    """Intersect a wrist-camera pixel ray with horizontal plane z=plane_z."""
    f = focal_length_px(height, fovy_deg)
    d_cam = np.array([(u - width / 2.0) / f, -(v - height / 2.0) / f, -1.0], dtype=float)
    d_cam /= np.linalg.norm(d_cam)
    d_world = cam_mat @ d_cam
    if abs(d_world[2]) < 1e-5:
        return None
    t = (plane_z - float(cam_pos[2])) / float(d_world[2])
    if t <= 0.0:
        return None
    hit = np.asarray(cam_pos, dtype=float) + t * d_world
    return (float(hit[0]), float(hit[1]), float(plane_z))


def _canonical_label(label: str) -> str:
    return label.strip().lower().replace(" ", "_")


def _parse_json_detections(raw_text: str, width: int, height: int) -> list[DetectedBox]:
    """Parse VLM JSON response [{label, box_2d: [ymin, xmin, ymax, xmax], confidence}]."""
    match = re.search(r"\[[\s\S]*\]", raw_text)
    if not match:
        return []
    try:
        items = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    out: list[DetectedBox] = []
    for item in items:
        if not isinstance(item, dict) or "label" not in item:
            continue
        box = item.get("box_2d")
        if not (isinstance(box, list) and len(box) == 4):
            continue
        ymin, xmin, ymax, xmax = [float(x) for x in box]
        # Gemini returns normalized [0..1000] box_2d coordinates
        cx = ((xmin + xmax) / 2.0) / 1000.0 * width
        cy = ((ymin + ymax) / 2.0) / 1000.0 * height
        raw_lbl = str(item["label"])
        lbl = _canonical_label(raw_lbl)
        plane_z = DEFAULT_PLANE_Z_M.get(raw_lbl.lower(), DEFAULT_PLANE_Z_M.get(lbl, 0.040))
        out.append(DetectedBox(label=lbl, cx_px=cx, cy_px=cy, confidence=float(item.get("confidence", 0.8)), plane_z_m=plane_z))
    return out


# Default color/height signatures for fast offline sim tests ONLY
SIM_OBJECT_SIGNATURES: dict[str, tuple[tuple[int, int, int], tuple[int, int, int], float, int]] = {
    "milk_carton": ((95, 110, 90), (130, 255, 255), 0.14, 60),
    "spice_jar": ((10, 120, 100), (26, 255, 255), 0.084, 30),
    "burner_coil": ((0, 120, 120), (12, 255, 255), 0.082, 40),
}


class HsvSimDetector:
    """Fast zero-cost detector for offline MuJoCo tests (not for real-world scenes)."""

    def detect(self, frame_bgr: np.ndarray) -> list[DetectedBox]:
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        boxes: list[DetectedBox] = []
        for label, (lo, hi, plane_z, min_area) in SIM_OBJECT_SIGNATURES.items():
            mask = cv2.inRange(hsv, np.array(lo, dtype=np.uint8), np.array(hi, dtype=np.uint8))
            area = int(cv2.countNonZero(mask))
            if area < min_area:
                continue
            M = cv2.moments(mask)
            if M["m00"] <= 0:
                continue
            cx = float(M["m10"] / M["m00"])
            cy = float(M["m01"] / M["m00"])
            conf = min(1.0, area / float(min_area * 12))
            boxes.append(DetectedBox(label=label, cx_px=cx, cy_px=cy, confidence=conf, plane_z_m=plane_z))

        # Detect unoccluded dark cooking_pot using minEnclosingCircle so white foam
        # inside the pot does not shift the centroid or break detection.
        pot_mask = cv2.inRange(hsv, np.array((0, 0, 20), dtype=np.uint8), np.array((180, 90, 65), dtype=np.uint8))
        contours, _ = cv2.findContours(pot_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest = max(contours, key=cv2.contourArea)
            area = float(cv2.contourArea(largest))
            if area >= 120.0:
                (cx, cy), rad = cv2.minEnclosingCircle(largest)
                if rad >= 8.0:
                    conf = min(1.0, area / 1500.0)
                    boxes.append(DetectedBox(label="cooking_pot", cx_px=float(cx), cy_px=float(cy), confidence=conf, plane_z_m=0.140))

        return boxes


class CyberwaveYOLODetector:
    """Open-vocabulary detector backed by Cyberwave's hosted YOLOE-26 model.

    Works on real-world kitchens with arbitrary text prompts (no color hacks).
    """

    def __init__(
        self,
        model_id: str = CYBERWAVE_YOLOE_SMALL,
        labels: tuple[str, ...] = DEFAULT_LABELS,
        conf_threshold: float = 0.25,
    ) -> None:
        self.model_id = model_id
        self.labels = list(labels)
        self.conf_threshold = conf_threshold
        self._model = None

    def _ensure_model(self):
        if self._model is None:
            from cyberwave import Cyberwave

            cw = Cyberwave()
            self._model = cw.models.load(self.model_id)
        return self._model

    def detect(self, frame_bgr: np.ndarray) -> list[DetectedBox]:
        ok, buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            return []
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        model = self._ensure_model()
        result = model.predict(
            image_base64=b64,
            prompt=", ".join(self.labels),
        )
        out: list[DetectedBox] = []
        for det in (result.detections if hasattr(result, "detections") else result):
            label = _canonical_label(str(getattr(det, "label", "") or det.get("label", "")))
            conf = float(getattr(det, "confidence", None) or det.get("confidence", 0.5))
            bbox = getattr(det, "bbox", None) or det.get("bbox") or det.get("xyxy")
            if not bbox or len(bbox) != 4:
                continue
            x1, y1, x2, y2 = [float(v) for v in bbox]
            plane_z = DEFAULT_PLANE_Z_M.get(label, 0.040)
            out.append(DetectedBox(label=label, cx_px=(x1 + x2) / 2.0, cy_px=(y1 + y2) / 2.0, confidence=conf, plane_z_m=plane_z))
        return out


class CyberwaveVLMDetector:
    """VLM grounding detector backed by Cyberwave's hosted Gemini 2.5 Flash model."""

    def __init__(
        self,
        model_id: str = CYBERWAVE_GEMINI_FLASH,
        labels: tuple[str, ...] = DEFAULT_LABELS,
    ) -> None:
        self.model_id = model_id
        self.labels = list(labels)
        self._model = None

    def _ensure_model(self):
        if self._model is None:
            from cyberwave import Cyberwave

            cw = Cyberwave()
            self._model = cw.models.load(self.model_id)
        return self._model

    def detect(self, frame_bgr: np.ndarray) -> list[DetectedBox]:
        h, w = frame_bgr.shape[:2]
        ok, buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            return []
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        prompt = (
            f"Detect any of these kitchen objects visible in the image: {', '.join(self.labels)}. "
            "Return ONLY a JSON array of objects with keys: "
            "label (string), box_2d ([ymin, xmin, ymax, xmax] scaled 0 to 1000), confidence (0 to 1)."
        )
        model = self._ensure_model()
        resp = model.predict(prompt=prompt, image_base64=b64)
        text = resp if isinstance(resp, str) else getattr(resp, "text", str(resp))
        return _parse_json_detections(text, w, h)


class LocalYOLOEDetector:
    """Open-vocabulary detector running locally (fits 4 GB VRAM) or on Colab T4.

    Zero API keys and zero Cyberwave credits. Requires ``pip install ultralytics``.
    """

    def __init__(
        self,
        weights: str = "yoloe-11s-seg.pt",
        labels: tuple[str, ...] = DEFAULT_LABELS,
        conf_threshold: float = 0.25,
    ) -> None:
        self.weights = weights
        self.labels = list(labels)
        self.conf_threshold = conf_threshold
        self._model = None

    def _ensure_model(self):
        if self._model is None:
            from ultralytics import YOLOE

            model = YOLOE(self.weights)
            model.set_classes(self.labels, model.get_text_pe(self.labels))
            self._model = model
        return self._model

    def detect(self, frame_bgr: np.ndarray) -> list[DetectedBox]:
        model = self._ensure_model()
        results = model.predict(frame_bgr, conf=self.conf_threshold, verbose=False)
        out: list[DetectedBox] = []
        for res in results:
            if res.boxes is None:
                continue
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy().astype(int)
            polys = list(res.masks.xy) if (res.masks is not None and hasattr(res.masks, "xy")) else [None] * len(xyxy)
            for (x1, y1, x2, y2), conf, cid, poly in zip(xyxy, confs, clss, polys):
                raw_lbl = self.labels[cid] if 0 <= cid < len(self.labels) else str(cid)
                lbl = _canonical_label(raw_lbl)
                plane_z = DEFAULT_PLANE_Z_M.get(raw_lbl.lower(), DEFAULT_PLANE_Z_M.get(lbl, 0.040))
                mask_poly = np.asarray(poly, dtype=np.float32) if (poly is not None and len(poly) >= 5) else None
                out.append(
                    DetectedBox(
                        label=lbl,
                        cx_px=float((x1 + x2) / 2.0),
                        cy_px=float((y1 + y2) / 2.0),
                        confidence=float(conf),
                        plane_z_m=plane_z,
                        xyxy=(int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))),
                        mask_polygon=mask_poly,
                    )
                )
        return out


class HybridDetector:
    """Open-vocab YOLOE-11s first, with optional per-label HsvSimDetector fallback.

    Gives strong real-world & textured-sim detections via ``LocalYOLOEDetector``
    while keeping flat untextured simulation primitives working until textured
    assets are uploaded. Set ``enable_fallback=False`` for real-world photos.
    """

    def __init__(
        self,
        primary: ObjectDetector | None = None,
        fallback: ObjectDetector | None = None,
        enable_fallback: bool = True,
    ) -> None:
        self.primary: ObjectDetector = primary if primary is not None else LocalYOLOEDetector()
        self.fallback: ObjectDetector = fallback if fallback is not None else HsvSimDetector()
        self.enable_fallback = bool(enable_fallback)
        self.last_sources: dict[str, str] = {}

    def detect(self, frame_bgr: np.ndarray) -> list[DetectedBox]:
        primary_boxes = self.primary.detect(frame_bgr)
        out = list(primary_boxes)
        seen_labels = {b.label for b in primary_boxes}
        sources: dict[str, str] = {lbl: "primary" for lbl in seen_labels}
        if self.enable_fallback:
            for box in self.fallback.detect(frame_bgr):
                if box.label not in seen_labels:
                    out.append(box)
                    seen_labels.add(box.label)
                    sources[box.label] = "fallback"
        self.last_sources = sources
        return out


class WristScanner:
    """Detects surroundings from wrist-cam RGB + FK and populates SceneMemory."""

    def __init__(
        self,
        fovy_deg: float = 58.0,
        detector: ObjectDetector | None = None,
        flip_180: bool = False,
        plane_z_offset: float = 0.0,
    ) -> None:
        self.fovy_deg = fovy_deg
        self.detector: ObjectDetector = detector if detector is not None else HsvSimDetector()
        self.flip_180 = bool(flip_180)
        self.plane_z_offset = float(plane_z_offset)
        self.memory = SceneMemory()

    def scan_frame(
        self,
        frame_bgr: np.ndarray,
        cam_pos: np.ndarray,
        cam_mat: np.ndarray,
        pose_name: str,
    ) -> list[SceneObjectEstimate]:
        """Run the configured detector on one wrist-cam frame and store 3D hits."""
        h, w = frame_bgr.shape[:2]
        det_input = cv2.rotate(frame_bgr, cv2.ROTATE_180) if self.flip_180 else frame_bgr
        boxes = self.detector.detect(det_input)
        found: list[SceneObjectEstimate] = []

        for box in boxes:
            cx_px = (w - 1.0 - box.cx_px) if self.flip_180 else box.cx_px
            cy_px = (h - 1.0 - box.cy_px) if self.flip_180 else box.cy_px
            plane_z = box.plane_z_m + self.plane_z_offset
            hit = project_pixel_to_plane(
                cx_px,
                cy_px,
                cam_pos,
                cam_mat,
                plane_z,
                w,
                h,
                self.fovy_deg,
            )
            if hit is None:
                continue
            est = SceneObjectEstimate(
                label=box.label,
                world_xyz=hit,
                confidence=box.confidence,
                seen_from_pose=pose_name,
            )
            self.memory.update(est)
            found.append(est)

        # Infer knob from unoccluded cooking_pot first (burner_coil can be occluded by the pot)
        if "stove_knob" not in self.memory.objects:
            anchor_label = "cooking_pot" if "cooking_pot" in self.memory.objects else ("burner_coil" if "burner_coil" in self.memory.objects else None)
            if anchor_label is not None:
                px, py, _ = self.memory.objects[anchor_label].world_xyz
                knob_est = SceneObjectEstimate(
                    label="stove_knob",
                    world_xyz=(px - 0.122, py, 0.040 + self.plane_z_offset),
                    confidence=0.80,
                    seen_from_pose=f"{pose_name}:inferred_from_{anchor_label}",
                )
                self.memory.update(knob_est)
                found.append(knob_est)

        return found


@dataclass(frozen=True)
class PotWatchPose:
    """Wrist-cam vantage angled down to clearly view the top surface of the pot."""

    cam_target_xyz: tuple[float, float, float]
    view_dir_xyz: tuple[float, float, float]
    pot_rim_xyz: tuple[float, float, float]
    elevation_deg: float


def compute_pot_watch_pose(
    pot_xy: tuple[float, float],
    pot_rim_z: float = 0.165,
    height_above_rim_m: float = 0.12,
    standoff_x_m: float = 0.16,
    arm_side_x: float = -1.0,
) -> PotWatchPose:
    """Compute a wrist-camera pose angled to see inside the top of the pot.

    Positions the gripper/wrist camera back toward the SO-101 base (``arm_side_x=-1``)
    and elevated above the rim so the pot's rim does not occlude the rising milk/foam,
    while keeping the arm clear of the steam column.
    """
    px, py = float(pot_xy[0]), float(pot_xy[1])
    cam_pos = np.array([px + arm_side_x * standoff_x_m, py, pot_rim_z + height_above_rim_m], dtype=float)
    rim_pt = np.array([px, py, pot_rim_z], dtype=float)
    vec = rim_pt - cam_pos
    norm = float(np.linalg.norm(vec))
    view_dir = vec / max(norm, 1e-6)
    horiz = float(np.hypot(view_dir[0], view_dir[1]))
    elevation_deg = math.degrees(math.atan2(-float(view_dir[2]), max(horiz, 1e-6)))
    return PotWatchPose(
        cam_target_xyz=(float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2])),
        view_dir_xyz=(float(view_dir[0]), float(view_dir[1]), float(view_dir[2])),
        pot_rim_xyz=(px, py, float(pot_rim_z)),
        elevation_deg=round(elevation_deg, 1),
    )


def pot_center_in_view(
    pot_rim_xyz: tuple[float, float, float],
    cam_pos: np.ndarray,
    cam_mat: np.ndarray,
    width: int = 320,
    height: int = 240,
    fovy_deg: float = 58.0,
    margin_frac: float = 0.12,
) -> bool:
    """Return True if the top center of the pot is cleanly inside the wrist_cam frame."""
    proj = project_world_to_pixel(pot_rim_xyz, cam_pos, cam_mat, width, height, fovy_deg)
    if proj is None:
        return False
    u, v, _ = proj
    return (
        width * margin_frac <= u <= width * (1.0 - margin_frac)
        and height * margin_frac <= v <= height * (1.0 - margin_frac)
    )


def compute_flame_peek_pose(
    burner_xy: tuple[float, float],
    burner_top_z: float = 0.120,
    standoff_x_m: float = 0.19,
    cam_height_offset_m: float = 0.025,
    arm_side_x: float = -1.0,
) -> PotWatchPose:
    """Compute a low, near-horizontal wrist-cam pose peeking between burner and pot bottom.

    Lets OpenCV or a VLM directly check for a live blue/orange flame ring without
    assuming any indicator LED exists on the stove.
    """
    bx, by = float(burner_xy[0]), float(burner_xy[1])
    cam_pos = np.array([bx + arm_side_x * standoff_x_m, by, burner_top_z + cam_height_offset_m], dtype=float)
    gap_pt = np.array([bx, by, burner_top_z + 0.008], dtype=float)
    vec = gap_pt - cam_pos
    view_dir = vec / max(float(np.linalg.norm(vec)), 1e-6)
    horiz = float(np.hypot(view_dir[0], view_dir[1]))
    elevation_deg = math.degrees(math.atan2(-float(view_dir[2]), max(horiz, 1e-6)))
    return PotWatchPose(
        cam_target_xyz=(float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2])),
        view_dir_xyz=(float(view_dir[0]), float(view_dir[1]), float(view_dir[2])),
        pot_rim_xyz=(bx, by, float(burner_top_z + 0.008)),
        elevation_deg=round(elevation_deg, 1),
    )
