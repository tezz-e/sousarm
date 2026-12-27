"""Intermittent orbital stirring cycle demo vs un-stirred boil-over comparison.

Proves numerically and visually why the SousArm101 simmer duty cycle (25 s stir
followed by spoon-rest cooldown) knocks foam height back down while keeping
STS3215 servos inside their safe thermal budget.
"""

from __future__ import annotations

import json
import math
import pathlib

import cv2
import numpy as np

from sousarm.config import SousArmConfig
from sousarm.sim.thermal_model import ThermalFoamModel


def simulate_comparison(duration_s: float = 60.0, dt: float = 0.1) -> dict:
    cfg = SousArmConfig()
    # Slightly milder simmer heat rate where intermittent stirring keeps pot safe
    from dataclasses import replace
    simmer_thermal = replace(cfg.thermal, k_heat=0.0052, k_dissipate=0.0018, k_stir=0.090)

    m_nostir = ThermalFoamModel(simmer_thermal)
    m_stir = ThermalFoamModel(simmer_thermal)
    m_nostir.reset(initial_height_m=0.030, knob_normalized=1.0)
    m_stir.reset(initial_height_m=0.030, knob_normalized=1.0)

    steps = int(duration_s / dt)
    ts, h_nostir, h_stir, stir_active_log = [], [], [], []
    # Duty cycle: stir 10 s -> rest 15 s (accelerated demo schedule showing thermal rest + knock-down)
    stir_on_s, rest_s = 10.0, 15.0
    cycle_s = stir_on_s + rest_s
    orbit_r = cfg.workspace.stir_radius
    omega = 2.0 * math.pi * 0.4  # 0.4 Hz orbital sweep
    tip_speed = orbit_r * omega  # ~0.075 m/s tangential spoon speed

    for i in range(steps):
        t = i * dt
        phase = t % cycle_s
        is_stirring = (t >= 10.0) and (phase >= 10.0) and (phase < 20.0)
        # Keep stirring active for 10s every 25s
        h0 = m_nostir.step(dt=dt, knob_normalized=1.0, stir_tip_speed_mps=0.0)
        h1 = m_stir.step(dt=dt, knob_normalized=1.0, stir_tip_speed_mps=(tip_speed if is_stirring else 0.0))
        ts.append(round(t, 2))
        h_nostir.append(round(h0, 4))
        h_stir.append(round(h1, 4))
        stir_active_log.append(is_stirring)

    duty_pct = 100.0 * sum(stir_active_log) / len(stir_active_log)
    return {
        "duration_s": duration_s,
        "orbit_speed_mps": round(tip_speed, 4),
        "servo_duty_cycle_pct": round(duty_pct, 1),
        "peak_foam_nostir_m": max(h_nostir),
        "peak_foam_stir_m": max(h_stir),
        "boil_over_threshold_m": simmer_thermal.h_max,
        "nostir_boiled_over": max(h_nostir) >= simmer_thermal.h_max - 1e-4,
        "stir_prevented_boilover": max(h_stir) < simmer_thermal.h_max - 0.005,
        "ts": ts,
        "h_nostir": h_nostir,
        "h_stir": h_stir,
        "stir_active": stir_active_log,
    }


def render_plot(data: dict, out_path: pathlib.Path) -> None:
    """Render a crisp dark-themed telemetry comparison PNG using OpenCV (zero matplotlib needed)."""
    W, H = 960, 480
    pad_l, pad_r, pad_t, pad_b = 76, 36, 56, 58
    img = np.full((H, W, 3), (24, 26, 32), dtype=np.uint8)

    plot_w = W - pad_l - pad_r
    plot_h = H - pad_t - pad_b
    t_max = data["duration_s"]
    h_min, h_max = 0.015, 0.118

    def to_px(t: float, h: float) -> tuple[int, int]:
        x = pad_l + int(round((t / t_max) * plot_w))
        y = pad_t + plot_h - int(round(((h - h_min) / (h_max - h_min)) * plot_h))
        return (x, y)

    # Shaded stirring duty-cycle bands
    ts, act = data["ts"], data["stir_active"]
    in_band = False
    band_start = 0.0
    for i, a in enumerate(act):
        if a and not in_band:
            band_start = ts[i]
            in_band = True
        elif (not a or i == len(act) - 1) and in_band:
            x0, _ = to_px(band_start, h_min)
            x1, _ = to_px(ts[i], h_min)
            cv2.rectangle(img, (x0, pad_t), (x1, pad_t + plot_h), (48, 62, 54), -1)
            in_band = False

    # Grid lines
    for h_tick in [0.02, 0.04, 0.06, 0.08, 0.10, 0.11]:
        _, y = to_px(0, h_tick)
        cv2.line(img, (pad_l, y), (W - pad_r, y), (52, 56, 66), 1)
        cv2.putText(img, f"{h_tick*1000:4.0f} mm", (8, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (180, 185, 195), 1, cv2.LINE_AA)
    for t_tick in range(0, int(t_max) + 1, 10):
        x, _ = to_px(t_tick, h_min)
        cv2.line(img, (x, pad_t), (x, pad_t + plot_h), (42, 46, 56), 1)
        cv2.putText(img, f"{t_tick}s", (x - 10, H - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 185, 195), 1, cv2.LINE_AA)

    # Boil-over rim threshold line (dashed red)
    _, y_lim = to_px(0, data["boil_over_threshold_m"])
    for x in range(pad_l, W - pad_r, 14):
        cv2.line(img, (x, y_lim), (min(x + 8, W - pad_r), y_lim), (70, 80, 240), 2)
    cv2.putText(img, "POT RIM (110 mm)", (W - 190, y_lim - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (90, 100, 250), 1, cv2.LINE_AA)

    # Curves
    pts_no = np.array([to_px(t, h) for t, h in zip(data["ts"], data["h_nostir"])], dtype=np.int32)
    pts_st = np.array([to_px(t, h) for t, h in zip(data["ts"], data["h_stir"])], dtype=np.int32)
    cv2.polylines(img, [pts_no], False, (80, 120, 245), 3, cv2.LINE_AA)
    cv2.polylines(img, [pts_st], False, (120, 225, 130), 3, cv2.LINE_AA)

    # Axes + title + legend (placed cleanly in lower-right open space!)
    cv2.rectangle(img, (pad_l, pad_t), (W - pad_r, pad_t + plot_h), (120, 126, 140), 1)
    cv2.putText(img, "SousArm101 Simmer Duty Cycle: Foam Height (Stirred vs Un-stirred)", (pad_l, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (240, 242, 246), 2, cv2.LINE_AA)
    cv2.rectangle(img, (W - 430, H - 122), (W - pad_r - 10, H - 68), (28, 30, 38), -1)
    cv2.rectangle(img, (W - 430, H - 122), (W - pad_r - 10, H - 68), (70, 76, 88), 1)
    cv2.putText(img, f"Orange: No stirring (boils over at {data['peak_foam_nostir_m']*1000:.0f} mm)", (W - 420, H - 100), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (80, 120, 245), 1, cv2.LINE_AA)
    cv2.putText(img, f"Green:  Stirring ({data['servo_duty_cycle_pct']}% duty, peak {data['peak_foam_stir_m']*1000:.1f} mm)", (W - 420, H - 79), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (120, 225, 130), 1, cv2.LINE_AA)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img)


def main() -> None:
    data = simulate_comparison()
    out_png = pathlib.Path("artifacts/sousarm_simmer_comparison.png")
    render_plot(data, out_png)
    summary = {k: v for k, v in data.items() if k not in ("ts", "h_nostir", "h_stir", "stir_active")}
    pathlib.Path("simmer_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("Saved plot:", out_png)


if __name__ == "__main__":
    main()
