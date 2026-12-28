"""Configure the native Cyberwave RL task for domain-randomized SO-101 knob shutoff."""

from __future__ import annotations

import json
import os

from dotenv import load_dotenv

from cyberwave import Cyberwave
from cyberwave.rl_tasks import (
    RLTaskClient,
    make_action_spec,
    make_default_ppo_rlmodule_config,
    make_joint_observation,
    make_observation_spec,
    make_position_delta_action,
    make_previous_action_observation,
)

TASK_UUID = "f1d5113f-261d-4bce-b436-6e48a360c6cf"
ENV_UUID = "143b12ac-5203-4c30-9abb-50c881c9d6a7"
SO101_TWIN_UUID = "9f16a251-eeb4-46d6-bdee-0ffb2c529865"
STOVE_TWIN_UUID = "8007f249-195a-409d-96dc-a228f007ce7f"
CAM_TWIN_UUID = "b7a73147-14fd-4707-aa19-35d8f45b2a37"


def main() -> None:
    load_dotenv()
    assert os.getenv("CYBERWAVE_API_KEY"), "CYBERWAVE_API_KEY missing"

    cw = Cyberwave()
    rl = RLTaskClient(cw)

    print("1. Ensuring scene entities (robot + stove) exist...")
    try:
        robot_res = rl.assign_articulation_entity(
            TASK_UUID,
            twin_uuid=SO101_TWIN_UUID,
            name="robot",
            base_type="fixed",
            actuators=[{"type": "xml_position", "target_names_expr": [r".*_[1-6]$"]}],
        )
        print("  robot:", robot_res.get("status", "ok"))
    except RuntimeError as e:
        print("  robot already assigned:", str(e)[:80])

    try:
        stove_res = rl.assign_articulation_entity(
            TASK_UUID,
            twin_uuid=STOVE_TWIN_UUID,
            name="stove",
            base_type="fixed",
            actuators=[{"type": "xml_position", "target_names_expr": [r".*stove_knob_joint$", r".*foam_height_joint$"]}],
        )
        print("  stove:", stove_res.get("status", "ok"))
    except RuntimeError as e:
        print("  stove already assigned:", str(e)[:80])

    print("2. Setting action spec (position-delta over SO-101 6 joints)...")
    action_spec = make_action_spec([
        make_position_delta_action(
            "joint_delta",
            entity="robot",
            target_names_expr=[r".*_[1-6]$"],
            scale=0.05,
        )
    ])
    rl.set_action_spec(TASK_UUID, action_spec)
    print("  action_spec OK")

    print("3. Setting observation spec (arm qpos/qvel + knob/foam state + prev action)...")
    obs_spec = make_observation_spec(
        {
            "policy": [
                make_joint_observation(
                    "robot_joint_pos",
                    kind="position",
                    entity="robot",
                    target_names_expr=[r".*_[1-6]$"],
                ),
                make_joint_observation(
                    "robot_joint_vel",
                    kind="velocity",
                    entity="robot",
                    target_names_expr=[r".*_[1-6]$"],
                ),
                make_joint_observation(
                    "stove_joint_pos",
                    kind="position",
                    entity="stove",
                    target_names_expr=[r".*stove_knob_joint$", r".*foam_height_joint$"],
                ),
                make_previous_action_observation("last_action", action_name="joint_delta"),
            ]
        },
        concatenate_terms={"policy": True},
    )
    rl.set_observation_spec(TASK_UUID, obs_spec)
    print("  observation_spec OK")

    print("4. Setting PPO RL config (200k timesteps)...")
    rl_cfg = make_default_ppo_rlmodule_config(
        hidden_layers=[256, 256],
        learning_rate=3e-4,
        rollouts=32,
        learning_epochs=4,
        mini_batches=4,
        timesteps=200000,
        experiment_name="sousarm101_knob_shutoff_ppo",
    )
    rl.set_rl_config_spec(TASK_UUID, rl_cfg)
    print("  rl_config_spec OK")

    print("5. Uploading task-local metrics.py source file...")
    metrics_source = '''"""Custom task metrics for SousArm101 knob shutoff."""

from __future__ import annotations

import math

import torch


def _knob_angle_rad(env, entity_name: str = "stove") -> torch.Tensor:
    entity = env.scene[entity_name]
    joint_names = list(getattr(entity.data, "joint_names", []))
    idx = next(
        (i for i, name in enumerate(joint_names) if name.endswith("stove_knob_joint")),
        0,
    )
    return entity.data.joint_pos[:, idx]


def knob_off_metric(env, threshold_deg: float = 10.0) -> torch.Tensor:
    """Return 1.0 when stove_knob_joint is within threshold_deg of OFF (0 deg)."""
    angle_deg = _knob_angle_rad(env).abs() * (180.0 / math.pi)
    return (angle_deg <= threshold_deg).float()


def knob_progress_metric(env, high_deg: float = 90.0) -> torch.Tensor:
    """Normalized progress in [0, 1] from HIGH (90 deg) toward OFF (0 deg)."""
    angle_deg = _knob_angle_rad(env).abs() * (180.0 / math.pi)
    return torch.clamp(1.0 - angle_deg / max(high_deg, 1e-6), min=0.0, max=1.0)
'''
    rl.upsert_source_file(TASK_UUID, "metrics.py", metrics_source)
    print("  metrics.py uploaded OK")

    print("6. Setting task_spec (roles, metrics, reward_terms, success, evaluation)...")
    task_spec = {
        "schema_version": 1,
        "objective": (
            "Reach the front-panel rotary stove knob and twist it from HIGH (90 deg) "
            "to OFF (0 deg) under randomized stove offsets (+/-3.5 cm) and knob damping/friction."
        ),
        "roles": {
            "robot": {"entity": "robot"},
            "stove": {"entity": "stove"},
        },
        "metrics": [
            {
                "name": "knob_off",
                "type": "custom",
                "roles": ["stove"],
                "params": {"threshold_deg": 10.0},
                "implementation": {"module": "metrics", "symbol": "knob_off_metric"},
            },
            {
                "name": "knob_progress",
                "type": "custom",
                "roles": ["stove"],
                "params": {"high_deg": 90.0},
                "implementation": {"module": "metrics", "symbol": "knob_progress_metric"},
            },
        ],
        "reward_terms": [
            {"name": "knob_shutoff_bonus", "metric": "knob_off", "weight": 5.0},
            {"name": "knob_turn_progress", "metric": "knob_progress", "weight": 1.0},
        ],
        "success": {
            "all": [{"metric": "knob_off", "op": ">=", "value": 0.9}],
            "hold_steps": 5,
        },
        "termination": {
            "max_steps": 300,
            "terminate_on_success": True,
            "terminate_on_failure": True,
        },
        "evaluation": {
            "episodes": 20,
            "minimum_success_rate": 0.8,
        },
    }
    rl._put(f"/api/v1/rl-tasks/{TASK_UUID}", json={"task_spec": task_spec})
    print("  task_spec OK")

    print("Done! RL Task configured:", TASK_UUID)
    print(json.dumps({"task_uuid": TASK_UUID, "env_uuid": ENV_UUID, "status": "configured"}, indent=2))


if __name__ == "__main__":
    main()
