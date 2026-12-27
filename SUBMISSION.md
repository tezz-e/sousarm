# SousArm101 submission

Track: Simulation Track

## Summary

SousArm101 is a stove-side cooking assistant for the SO-101 6-DOF arm that works from a single wrist-mounted camera. When milk rises toward the rim, the arm detects the foam, turns the stove knob off through physical contact, dips below the pot to verify the burner is dark, waits for the foam to settle, and fires a `BoilOverPrevented` alert.

Cyberwave hosts the 3D scene (`so101`, custom `hotplate_stove`, and `wrist_cam`), streams the camera feed, mirrors every joint and knob angle live via `twin.joints.set`, and delivers alerts via `so101.alerts.create`. Contact rollouts run on a local MuJoCo twin (`assets/kitchen_station/mjcf/sousarm_mjx_rl.xml`) with no knob actuator because the hosted stove knob returns to `0°` on its own, `import-policy` is in early access (`HTTP 403`), native RL export expects a simplified base collision mesh (`HTTP 400`), and hosted VLM calls return `HTTP 402`.

## Verified results

- Live Cyberwave run (`artifacts/cloud_wrist_hybrid_rl/last_run_report.json`, 80 s, `v2` policy): foam rose from `31.6%` to `80.3%` (peak `80.9%`), knob rotated from `90°` to `1.0°` with zero unintended contacts (`1328.1 mA` peak), burner crop read `blue=0.00%` and `orange=0.00%`, foam settled to `31.6%` (below `40%`), and `BoilOverPrevented` appeared in the UI.
- Contact-RL trained with MJX on Colab T4 across 256 parallel environments, evaluated unmasked on unseen knob widths and shifted stoves: `v3d` hit `90.8%` shutoff (`40.8%` zero-collision); fine-tuning into `v3e` raised zero-collision runs to `65.0%` (`80.0%` shutoff, `51.7%` both).
- Real stove photos (7 images, no simulation fallback): `YOLOE-11s` located the pot on 7/7. Across 5 labeled burner-state photos, `Qwen/Qwen3.5-4B` (`burner_active`) scored 5/5 (HSV and `Qwen2.5-VL-3B` scored 4/5). On 4 knob-angle photos, `Qwen/Qwen3.5-4B` scored 2/4, so deterministic CV (`KnobInspector`) stays primary for knob orientation.
- Unit tests: 40/40 passing (`pytest -v`).

## Demo media

- Video: `docs/demo.mp4` (56 s, 5.4 MB)
- Decision map: `docs/decision_map.png`
- Storyboard: `artifacts/cloud_wrist_hybrid_rl/cloud_wrist_hybrid_rl_storyboard.png`
- Real-photo check: `artifacts/real_world_eval/real_world_contact_sheet.png`

Video flow:
1. Cyberwave 3D scene alongside the upright live `wrist_cam` feed.
2. Active-vision stove sweep and milk foam rising to the rim.
3. Approach, clamp, and `90°` to `1.0°` knob shutoff mirrored live into Cyberwave.
4. Under-pot burner check, cool-down, and `BoilOverPrevented` alert.
