# SousArm101

A simulated stove-side cooking assistant for the SO-101 6-DOF arm, built for the Cyberwave Builders Program (Cohort 3, Simulation Track).

When milk starts to boil over, the arm watches the pot from one wrist-mounted camera, turns the stove knob off through physical contact, checks underneath the pot that the burner is off, and raises an alert once the foam drops. It also runs a separate stirring task that picks up an upright wooden spoon, stirs the pot with an RL policy, and puts the spoon back in its holder.

## Demo videos

Boil-over shutoff (recorded from the Cyberwave dashboard):

<video src="./docs/demo.mp4" controls width="100%"></video>

If inline playback does not load, open [`docs/demo.mp4`](./docs/demo.mp4) directly (56 s, 5.4 MB). It shows the Cyberwave 3D scene next to the upright `wrist_cam` feed from sweep through knob shutoff and alert.

Autonomous stirring (rendered from local MuJoCo, burner off): [`docs/stir_demo.mp4`](./docs/stir_demo.mp4) (32 s, 4.8 MB). It shows `YOLOE-11s` + HSV collar detection, `wrist_cam` servoing, free-body contact pickup, a 3-loop MJX Stir-RL orbit with zero wall hits, and stereo re-docking. See [Cyberwave and local MuJoCo](#cyberwave-and-local-mujoco) for why this clip is rendered locally.

## Decision and architecture map

![SousArm101 system and decision map](./docs/decision_map.png)

## How it works

### Perception (`src/sousarm/perception/`)

Everything runs from one RGB camera mounted on the gripper. Unlike a fixed overhead camera, which needs a wall or ceiling mount and cannot see under the pan, the arm moves the lens to each angle it needs: over the rim to watch foam rise, in front of the stove to locate the knob, and down beside the pot to check the burner.

`HybridDetector` locates the pot, stove, and knob without hardcoded coordinates. It tries open-vocabulary `YOLOE-11s` (`yoloe-11s-seg.pt`) first. Because `YOLOE-11s` ignores flat grey CAD shapes in Cyberwave, missing labels fall back one by one to `HsvSimDetector`. Real-photo runs turn that fallback off.

`detect_pot_roi` fits an elliptical mask to the pot rim so it adapts across camera views. `FoamDetector` tracks white foam coverage inside that ring and masks out wooden spoon hues to avoid false alarms while stirring. It waits for two consecutive frames over threshold before acting. A coupled thermal ODE (`src/sousarm/sim/thermal_model.py`) drives `foam_height_joint` from knob angle and stirring speed. Foam rises under heat and settles after shutoff.

### Control and RL training (`src/sousarm/control/`, `scripts/`)

Damped least-squares inverse kinematics handles coarse moves between viewpoints. Early knob-turning tests used behavior cloning from scripted demos. That worked with kinematic coupling, then scored `0/20` once full contact physics turned on (`eval_dgpo_pure_contact_report.json`).

The final grasp and twist use a reinforcement learning policy trained with MJX (JAX GPU-accelerated MuJoCo) on a Google Colab T4. It runs 256 parallel environments inside `assets/kitchen_station/mjcf/sousarm_mjx_rl.xml`. Solid primitive collisions cover the countertop, stove, pot, arm links, and camera housing. The arm has to push the knob fin against damping and friction. Weights export to `.npz` files for pure-NumPy inference.

Getting clean contact took five iterations:

- `v2` solved the solid-collision scene (`74%` shutoff, `44%` clean with the side-mounted camera).
- Moving `wrist_cam` above the fixed jaw made the image upright. `-90°` wrist-roll clearance jumped from `2.9 cm` to `5.0 cm`. `v2` clean episodes rose to `58%` with no retraining.
- Adding policy deltas to measured joint angles let the arm droop under gravity when idle. Adding deltas to the previous commanded target fixed that sag in `v3`.
- `v3c` masked jaw-to-stove contacts during training. The policy learned to brace on the stove front (`0%` strict clean runs). `v3d` removed that mask and shifted the alignment target slightly forward so jaw tips clear the front panel. Unseen-width shutoff hit `90.8%` (`40.8%` clean).
- `v3e` fine-tuned `v3d` on Colab T4 with a stronger collision penalty. Clean runs reached `65.0%` (`51.7%` both shutoff and clean), and jaw-to-stove hits dropped by half.

### Shutoff verification (`src/sousarm/control/shutoff_gate.py`)

A turned knob does not prove the heat is off. After twisting, the arm dips to inspect the gap directly under the pot. `FlameInspector` checks a tight crop (`check_blue=True`) for blue or orange gas flames and red or orange electric rings. The crop stops below the blue milk carton. `KnobInspector` reads fin orientation deterministically. `evaluate_shutoff_gate` posts `BoilOverPrevented` only when four checks pass: knob at `5°` or lower, dark burner crop, foam settled below threshold (`30%` default; `40%` in the recorded live run), and zero unintended collisions. Otherwise it posts `ShutoffUnverified` with the failed check.

## Cyberwave and local MuJoCo

Cyberwave hosts the 3D scene (`so101`, a custom `hotplate_stove` with 6 procedural STL meshes, and `wrist_cam`). It streams live RGB frames through `wcam.get_frame("numpy")`, mirrors joint and knob positions via `twin.joints.set`, and displays alerts via `so101.alerts.create`.

Four environment details keep part of the loop local:

- Contact physics for the knob: Cyberwave's `hotplate_stove` defaults `stove_knob_joint` to `0.0`, so the knob returns from `90°` to `0°` on its own in `1.5 s`. Rollouts run on a local MuJoCo twin (`assets/kitchen_station/mjcf/sousarm_mjx_rl.xml`) with no knob actuator. That forces the arm to move the knob through friction before each step mirrors back into Cyberwave.
- Local policy inference: `import-policy` is in early access per workspace (`HTTP 403`), and `regenerate_scene_cfg` expects a simplified collision mesh on the base link of `the-robot-studio/so101` (`HTTP 400`). Exporting weights to NumPy keeps runtime inference small with no GPU needed.
- Local and Colab perception: hosted `google/models/gemini-25-flash` calls return `HTTP 402` on the current workspace account. Live detection runs locally with `YOLOE-11s` and OpenCV. An optional Colab T4 bridge (`src/sousarm/perception/colab_vlm_bridge.py`) runs `Qwen/Qwen3.5-4B` on real stove photos.
- Free-body stirring and video capture: Cyberwave has no runtime weld or attach constraint for a held tool, and the hosted SO-101 STL jaws lack friction pads so a free-body (`fixed_base=False`) spoon slips during lift. Keeping the spoon `fixed_base=True` stops it from falling, but Cyberwave then skips streaming its pose to the browser's Three.js viewport, and `teleport_twin_in_simulation` runs at roughly 1.4 Hz (650 to 700 ms per HTTP call) against 15 to 30 Hz MQTT joint updates, which makes the spoon jitter. Local MuJoCo (`assets/kitchen_station/mjcf/sousarm_stir_scene.xml`) renders `docs/stir_demo.mp4` at 30 fps with real contact physics; live runs of `scripts/run_cyberwave_stir_demo.py` still mirror poses into Cloud MuJoCo and post `SimmerStirComplete` alerts.

## Results

### Live Cyberwave wrist-camera run

![Live Cyberwave 8-frame wrist_cam storyboard](./artifacts/cloud_wrist_hybrid_rl/cloud_wrist_hybrid_rl_storyboard.png)

In `artifacts/cloud_wrist_hybrid_rl/last_run_report.json` (`v2` policy, 80 s end to end), foam rose from `31.6%` to `80.3%` (peak `80.9%`). The knob turned from `90°` to `1.0°` in 26 steps with zero unintended contacts (`1328.1 mA` peak). The burner crop read `blue=0.00%` and `orange=0.00%`. Foam settled to `31.6%` (below `40%`), and `BoilOverPrevented` appeared in the UI.

### Offline contact-RL evaluations

Evaluations read raw contacts from MuJoCo's `data.contact` buffer across unseen knob widths and shifted stove positions:

| Policy | Shutoff success | Zero unintended contact | Both |
| :--- | :--- | :--- | :--- |
| `v2` (top camera, 100 eps) | 74% (`< 10°`) | 58% | 46% |
| `v3c` (masked training, 100 eps) | 59% (`<= 5°`) | 0% | 0% |
| `v3d` (unmasked, 120 eps, 4.22M steps) | 90.8% (`<= 5°`) | 40.8% | 37.5% |
| `v3e` (collision fine-tune, 120 eps, +2.30M steps) | 80.0% (`<= 5°`) | 65.0% | 51.7% |

`v3e` trades some raw shutoff rate for cleaner contact; the live demo runner uses `v2` from the recorded zero-contact run. Full breakdowns live in `eval_contact_rl_v2_honest_report.json`, `eval_contact_rl_v3_honest_report.json`, `eval_contact_rl_v3d_honest_report.json`, and `eval_contact_rl_v3e_honest_report.json`. Training logs are in `contact_rl_v3d_training_report.json` and `contact_rl_v3e_training_report.json`.

### Real stove photo check

![Real-world 7-photo perception benchmark](./artifacts/real_world_eval/real_world_contact_sheet.png)

Tested with `scripts/eval_real_world_perception.py` on 7 images with no HSV fallback. `YOLOE-11s` found the pot on 7/7 images, including steaming and stainless-steel cookware. On 5 photos labeled for burner state, tight-crop HSV scored 4/5 (glare false positive on a bare electric coil). `Qwen2.5-VL-3B` also scored 4/5 (missed a thin red radiant ring). `Qwen/Qwen3.5-4B` prompted for `burner_active` scored 5/5. On 4 knob-orientation photos, `Qwen/Qwen3.5-4B` scored 2/4 because it mixed up the angle convention, so deterministic CV (`KnobInspector`) stays in charge of knob angle.

### Simmer stirring and tests

Simmer stirring (`simmer_report.json`): un-stirred foam peaked at `110.0 mm` (boil-over). Intermittent stirring at a `33.3%` servo duty cycle kept it at `98.3 mm`.

Offline Stir-RL evaluation (`eval_stir_rl_honest_report.json`, 100 unseen-perturbation episodes): residual Stir-RL raised zero-hit episodes from `16.0%` (open-loop IK) to `50.0%` and dropped mean pot wall hits from `22.1` to `9.92` (`26.8 mm` vs `32.43 mm` tracking error). The standalone run recorded in `docs/stir_demo.mp4` kept the spoon inside the pot for `100.0%` of the orbit with `0` wall hits and re-docked `5.8 mm` from the holder center.

Unit tests: 45/45 passing (`pytest -v`).

## Running it

Python 3.13 with `uv`. Copy `.env.example` to `.env` and fill in `CYBERWAVE_API_KEY` plus your environment and twin IDs. `.env`, `yoloe-*.pt`, and `mobileclip_*.ts` are gitignored.

```powershell
uv venv --python 3.13 .venv
uv pip install --python .venv\Scripts\python.exe -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest -v

# Zero-credit local dry run (boil-over)
.\.venv\Scripts\python.exe scripts\run_cyberwave_wrist_demo.py --dry-run

# Unified demo launcher (pick boil-over, stir, or both in sequence)
.\.venv\Scripts\python.exe -u scripts\run_demo.py --task stir --dry-run --record-mp4 docs\stir_demo.mp4
.\.venv\Scripts\python.exe -u scripts\run_demo.py --task boilover
.\.venv\Scripts\python.exe -u scripts\run_demo.py --task full --record-mp4 docs\stir_demo.mp4

# Live Cyberwave simulation run (boil-over directly)
.\.venv\Scripts\python.exe scripts\run_cyberwave_wrist_demo.py --detector hybrid --keep-alive-s 30

# Unmasked 120-episode unseen-geometry evals
.\.venv\Scripts\python.exe scripts\eval_contact_rl_v3d_honest.py --weights sousarm_knob_contact_rl_v3d_weights.npz --episodes 120 --out eval_contact_rl_v3d_honest_report.json
.\.venv\Scripts\python.exe scripts\eval_contact_rl_v3d_honest.py --weights sousarm_knob_contact_rl_v3e_weights.npz --episodes 120 --out eval_contact_rl_v3e_honest_report.json
```

## Known limits

- Untested on a physical SO-101 arm.
- `YOLOE-11s` ignores flat grey CAD shapes inside Cyberwave, so simulation falls back to HSV per missing label.
- Local MJCFs mount `wrist_cam` above the fixed jaw; the Cyberwave twin keeps its original offset with an upright rotation.

## Repository layout

- `src/sousarm/perception/`: detectors, dynamic rim ROI, foam tracking, flame and knob checks, optional Colab VLM bridge
- `src/sousarm/control/`: IK, grasp monitoring, safety limits, shutoff gate, state machine
- `src/sousarm/sim/`: coupled thermal-fluid foam model
- `src/sousarm/backends/`: local MuJoCo and Cyberwave SDK adapters
- `assets/kitchen_station/`: procedural stove meshes and MJCF scenes
- `docs/`: demo videos (`demo.mp4`, `stir_demo.mp4`) and decision map
- `scripts/`: demo runner, Colab MJX and VLM scripts, evaluators
- `tests/`: 10 test modules (45 tests)
