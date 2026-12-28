# SousArm101 submission

Track: Simulation Track

## Summary

SousArm101 is a stove-side assistant for the SO-101 arm with two tasks. When milk starts to boil over, it watches the pot from a wrist camera, twists the stove knob off through physical contact, checks under the pot that the burner is dark, waits for foam to settle, and fires a `BoilOverPrevented` alert. For stirring, it locates an upright wooden spoon, aligns with the wrist camera, grasps and lifts the spoon, stirs 3 loops inside the pot with a residual RL policy, and re-docks it in the holder.

Cyberwave hosts the 3D scene (`so101`, custom `hotplate_stove`, `wrist_cam`), streams the wrist camera, mirrors joint and knob angles live, and displays alerts. Contact-RL rollouts run in local MuJoCo because the hosted stove knob springs back to 0° on its own and workspace policy/VLM endpoints are restricted.

## Results

- Boil-over live run (Cyberwave): caught rising foam, turned the knob from 90° to 1° with zero unintended collisions, verified the burner was off, waited for foam to settle, and posted `BoilOverPrevented`.
- Knob Contact-RL (120 unseen-geometry episodes): `v3d` reached 90.8% shutoff (40.8% collision-free); collision fine-tuning (`v3e`) raised collision-free runs to 65.0% (80.0% shutoff, 51.7% both).
- Stirring Contact-RL (100 unseen-perturbation episodes): raised collision-free episodes from 16% (open-loop IK) to 50% and cut pot wall hits from 22.1 to 9.9 per episode. The recorded standalone run stayed inside the pot for all 3 loops with 0 hits and re-docked 5.8 mm from the holder center.
- Real stove photos (7 images, no sim fallback): `YOLOE-11s` found the pot on 7/7; `Qwen3.5-4B` classified burner state on 5/5 (vs 4/5 for HSV), while deterministic CV stayed primary for knob angle where the VLM scored 2/4.
- Unit tests: 45/45 passing (`pytest -v`).

## Demo media

- `docs/demo.mp4` (56 s, 5.4 MB): boil-over shutoff recorded live from the Cyberwave 3D scene and upright `wrist_cam`.
- `docs/stir_demo.mp4` (32 s, 4.8 MB): standalone stirring rendered from local MuJoCo with `wrist_cam`/`overhead_cam` PiP.
- `docs/decision_map.png`: decision loop for both tasks.
- `artifacts/cloud_wrist_hybrid_rl/cloud_wrist_hybrid_rl_storyboard.png` and `artifacts/real_world_eval/real_world_contact_sheet.png`: live run storyboard and real-photo benchmark.

`docs/stir_demo.mp4` is rendered from local MuJoCo instead of the Cyberwave dashboard because Cyberwave has no runtime attach or weld constraint for a held tool, and the hosted SO-101 STL jaws slip when lifting a free-body spoon. Keeping the spoon fixed-base prevents it from falling, but Cyberwave then stops streaming its pose to the browser's Three.js viewport, and HTTP teleporting (~1.4 Hz) jitters against MQTT joint updates. Rendering locally shows smooth 30 fps contact physics while live runs still mirror into Cloud MuJoCo and post `SimmerStirComplete` alerts.
