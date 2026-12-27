"""Real-world photo stress test for SousArm101's open-vocab perception pipeline.

Runs LocalYOLOEDetector (yoloe-11s-seg.pt, NO HSV fallback!), mask-based
detect_pot_roi_from_mask, bbox-driven FlameInspector.tight_under_pot_roi, and
KnobInspector across diverse real-world stove/pot/milk photos (stainless steel,
dark pots, gas LPG flames, electric coil, induction boiling milk, unlit stove).

Saves per-image annotated overlays, a combined contact sheet, and an honest
JSON report (artifacts/real_world_eval/real_world_eval_report.json).
"""

from __future__ import annotations

import json
import pathlib
import time

import cv2
import numpy as np

from sousarm.perception.foam_detector import (
    FoamDetector,
    detect_pot_roi_from_bbox,
    detect_pot_roi_from_mask,
)
from sousarm.perception.knob_inspector import FlameInspector, KnobInspector
from sousarm.perception.wrist_scanner import LocalYOLOEDetector, POT_LABELS, select_primary_pot


# Honest ground-truth metadata for each image
TEST_CASES: list[dict] = [
    {
        "path": "artifacts/flame_check_lit_gas.png",
        "kind": "lit_gas_stove",
        "expect_pot": True,
        "expect_flame": True,
    },
    {
        "path": "artifacts/flame_check_unlit_gas.png",
        "kind": "unlit_gas_stove",
        "expect_pot": False,
        "expect_flame": False,
    },
    # Note: milk_boiling_over_induction.jpg visibly has a glowing red ceramic/induction ring
    {
        "path": "artifacts/real_world_eval/milk_boiling_over_induction.jpg",
        "kind": "milk_boiling_over",
        "expect_pot": True,
        "expect_flame": True,
    },
    {
        "path": "artifacts/real_world_eval/milk_on_stove.jpg",
        "kind": "milk_on_stove",
        "expect_pot": True,
        "expect_flame": None,
    },
    {
        "path": "artifacts/real_world_eval/steam_boiling_pot.jpg",
        "kind": "stainless_pot_steam",
        "expect_pot": True,
        "expect_flame": None,
    },
    {
        "path": "artifacts/real_world_eval/electric_coil_hotplate.jpg",
        "kind": "electric_coil_unlit",
        "expect_pot": False,
        "expect_flame": False,
    },
    {
        "path": "artifacts/real_world_eval/electric_stove.jpg",
        "kind": "electric_stove_overview",
        "expect_pot": False,
        "expect_flame": False,
    },
]


def _draw_vis(
    frame_bgr: np.ndarray,
    boxes,
    pot_roi,
    gap_roi,
    flame_res,
    title: str,
) -> np.ndarray:
    vis = frame_bgr.copy()
    for b in boxes:
        if b.mask_polygon is not None and len(b.mask_polygon) >= 3:
            pts = b.mask_polygon.astype(np.int32).reshape(-1, 1, 2)
            overlay = vis.copy()
            cv2.fillPoly(overlay, [pts], (255, 180, 0))
            vis = cv2.addWeighted(overlay, 0.22, vis, 0.78, 0)
        if b.xyxy is not None:
            x1, y1, x2, y2 = b.xyxy
            cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 200, 0), 2)
            cv2.putText(
                vis,
                f"{b.label} {b.confidence:.2f}",
                (x1, max(16, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 220, 0),
                2,
                cv2.LINE_AA,
            )
    if pot_roi is not None:
        axes = (pot_roi.radius, pot_roi.radius_y or pot_roi.radius)
        cv2.ellipse(vis, (pot_roi.cx, pot_roi.cy), axes, pot_roi.angle_deg, 0, 360, (0, 255, 0), 2)
    if gap_roi is not None and flame_res is not None:
        fc = (0, 0, 255) if flame_res.flame_detected else (0, 220, 0)
        cv2.rectangle(vis, (gap_roi[0], gap_roi[1]), (gap_roi[2], gap_roi[3]), fc, 2)
    h, w = vis.shape[:2]
    cv2.rectangle(vis, (0, 0), (w, 30), (16, 20, 26), -1)
    fl_txt = (
        f"FLAME={'ON' if flame_res.flame_detected else 'OFF'} (B={flame_res.blue_flame_ratio*100:.1f}% O={flame_res.orange_flame_ratio*100:.1f}%)"
        if flame_res is not None
        else "no_pot_gap"
    )
    cv2.putText(vis, f"{title} | {fl_txt}", (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 245, 250), 1, cv2.LINE_AA)
    return vis


def main() -> None:
    out_dir = pathlib.Path("artifacts/real_world_eval")
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    det = LocalYOLOEDetector(weights="yoloe-11s-seg.pt", conf_threshold=0.20)
    det._ensure_model()
    print(f"Loaded YOLOE-11s-seg in {time.time() - t0:.1f}s")

    flame_insp = FlameInspector()
    knob_insp = KnobInspector()
    results = []
    tiles = []

    for case in TEST_CASES:
        p = pathlib.Path(case["path"])
        if not p.exists():
            print(f"SKIP missing: {p}")
            continue
        img = cv2.imread(str(p))
        if img is None:
            print(f"SKIP unreadable: {p}")
            continue

        boxes = det.detect(img)
        pot_boxes = [b for b in boxes if b.label in POT_LABELS]
        knob_boxes = [b for b in boxes if b.label == "stove_knob"]

        pot_roi = None
        pot_roi_src = "none"
        foam_pct = None
        gap_roi = None
        flame_res = None

        best_pot = select_primary_pot(boxes, img.shape)
        if best_pot is not None:
            if best_pot.mask_polygon is not None:
                pot_roi = detect_pot_roi_from_mask(best_pot.mask_polygon, img.shape)
                if pot_roi is not None:
                    pot_roi_src = "yoloe_mask"
            if pot_roi is None and best_pot.xyxy is not None:
                pot_roi = detect_pot_roi_from_bbox(best_pot.xyxy, img.shape)
                if pot_roi is not None:
                    pot_roi_src = "yoloe_bbox"
            if pot_roi is not None:
                foam_pct = round(FoamDetector(pot_roi).analyze(img).foam_ratio * 100.0, 1)
            gap_roi = FlameInspector.tight_under_pot_roi(img, pot_bbox_xyxy=best_pot.xyxy)
            flame_res = flame_insp.inspect(img, roi_xyxy=gap_roi)
        else:
            flame_res = flame_insp.inspect(img)

        knob_checks = []
        for kb in knob_boxes[:2]:
            kr = knob_insp.inspect(img, roi_xyxy=kb.xyxy)
            knob_checks.append({
                "conf": round(kb.confidence, 2),
                "is_on": kr.is_on,
                "axis_deg": kr.pointer_axis_deg,
                "reason": kr.reason,
            })

        pot_ok = (len(pot_boxes) > 0) == case["expect_pot"] if case["expect_pot"] is not None else None
        flame_ok = (flame_res.flame_detected == case["expect_flame"]) if case["expect_flame"] is not None else None

        rec = {
            "image": str(p),
            "kind": case["kind"],
            "n_detections": len(boxes),
            "detections": [{"label": b.label, "conf": round(b.confidence, 2), "has_mask": b.mask_polygon is not None} for b in boxes],
            "pot_detected": len(pot_boxes) > 0,
            "pot_ok": pot_ok,
            "pot_roi_source": pot_roi_src,
            "foam_ratio_pct": foam_pct,
            "flame_detected": flame_res.flame_detected,
            "blue_pct": round(flame_res.blue_flame_ratio * 100.0, 2),
            "orange_pct": round(flame_res.orange_flame_ratio * 100.0, 2),
            "flame_ok": flame_ok,
            "knob_checks": knob_checks,
        }
        results.append(rec)
        print(
            f"{case['kind']:24s} | dets={len(boxes)} | pot={rec['pot_detected']} (ok={pot_ok}, src={pot_roi_src}) | "
            f"flame={rec['flame_detected']} (ok={flame_ok}, B={rec['blue_pct']}%, O={rec['orange_pct']}%)"
        )

        vis = _draw_vis(img, boxes, pot_roi, gap_roi, flame_res, case["kind"])
        cv2.imwrite(str(out_dir / f"vis_{p.stem}.png"), vis)
        tiles.append(cv2.resize(vis, (420, 300)))

    if tiles:
        cols = 2
        while len(tiles) % cols != 0:
            tiles.append(np.zeros_like(tiles[0]))
        rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
        cv2.imwrite(str(out_dir / "real_world_contact_sheet.png"), np.vstack(rows))

    pot_eval = [r for r in results if r["pot_ok"] is not None]
    flame_eval = [r for r in results if r["flame_ok"] is not None]
    report = {
        "model": "yoloe-11s-seg.pt (zero-shot, NO HSV fallback)",
        "total_images": len(results),
        "pot_detection_accuracy": f"{sum(1 for r in pot_eval if r['pot_ok'])}/{len(pot_eval)}",
        "flame_check_accuracy": f"{sum(1 for r in flame_eval if r['flame_ok'])}/{len(flame_eval)}",
        "results": results,
    }
    (out_dir / "real_world_eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nSUMMARY:", json.dumps({k: v for k, v in report.items() if k != "results"}, indent=2))


if __name__ == "__main__":
    main()
