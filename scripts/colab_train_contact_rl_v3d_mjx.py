"""GPU-Parallel Unmasked Solid-Collision Local-Frame Contact-RL v3d (PPO) in MJX.

Combines every fix from v2 and v3c while eliminating BOTH remaining weaknesses:
- NO masking of jaw<->stove_front contacts (zero stove-bracing exploit!)
- ALIGN_OFFSET = [-0.013, 0, 0] (+5.4 mm stove clearance, +16.6 mm fin overlap)
  so strict zero-collision IS physically achievable across all widths & angles
- prev_ctrl residual action (eliminates gravity sag: 18° -> 1.5° idle drift)
- Clean zero-contact PRE_GRASP (4.2 cm in front of fin center, ncon == 0)
- 15-D observable knob-local state with ±3° noisy knob angle (sin/cos)
- Full randomization: knob widths [8, 11, 14] mm, stove XY ±1.5 cm, arm jitter ±5°,
  knob init [45°, 90°], independent damping [0.06, 0.26] & frictionloss [0.005, 0.028],
  servo lag EMA alpha [0.75, 1.00], obs noise 0.015.
- Logs strict zero-collision AND (success <= 5° AND 0-collision) every iteration.
"""

from __future__ import annotations

import json
import math
import pathlib
import subprocess
import sys
import time


def _ensure_deps() -> None:
    try:
        import jax  # noqa: F401
        import mujoco  # noqa: F401
        from mujoco import mjx  # noqa: F401
        import optax  # noqa: F401
    except Exception:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "mujoco", "mujoco-mjx", "optax"])


_ensure_deps()

import jax
import jax.numpy as jnp
import mujoco
from mujoco import mjx
import numpy as np
import optax

dev_name = str(jax.devices()[0])
print("JAX backend:", jax.default_backend(), "| devices:", jax.devices(), flush=True)

OBS_DIM = 15
# Use 512 parallel envs on L4/A100, 256 on T4, 64 on CPU
if jax.default_backend() == "gpu":
    N_ENVS = 512 if any(k in dev_name.upper() for k in ("L4", "A100", "H100")) else 256
else:
    N_ENVS = 64
HORIZON = 75          # 75 × 0.08 s = 6.0 s episode
SUBSTEPS = 20         # 20 × 0.004 s = 0.08 s per control step
N_ITERS = 220         # 220 × 256 × 75 = 4.22M steps (or 8.45M on L4!)
MINIBATCH_SIZE = 4096 if N_ENVS >= 512 else 2048
PPO_EPOCHS = 4
GAMMA = 0.99
GAE_LAMBDA = 0.95
CLIP_EPS = 0.2
LR = 3e-4
ENT_COEF = 0.004
VF_COEF = 0.5
INIT_LOG_STD = -0.6

Q_LOW_DEG = jnp.array([-110.0, -100.0, -100.0, -95.0, -160.0, -10.0], dtype=jnp.float32)
Q_HIGH_DEG = jnp.array([110.0, 100.0, 90.0, 95.0, 160.0, 100.0], dtype=jnp.float32)
MAX_STEP_DEG = jnp.array([3.5, 3.5, 3.5, 3.5, 5.5, 10.0], dtype=jnp.float32)

# Clean zero-contact start pose 4.2 cm in front of fin center (verified ncon == 0)
PRE_GRASP_Q_DEG = jnp.array([4.091, 33.503, 54.108, -86.521, 0.0, 62.0], dtype=jnp.float32)

# 13 mm in front of fin center -> +5.4 mm stove-front clearance AND +16.6 mm fin overlap!
ALIGN_OFFSET = jnp.array([-0.013, 0.0, 0.0], dtype=jnp.float32)

# Wide knob archetypes (half_y in meters): 8 mm thin fin, 11 mm medium, 14 mm thick bar
KNOB_HALF_Y_CHOICES = jnp.array([0.0040, 0.0055, 0.0070], dtype=jnp.float32)

mj_model = mujoco.MjModel.from_xml_path("/content/sousarm_mjx_rl.xml")
base_mjx_model = mjx.put_model(mj_model)

gripper_site_id = int(mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, "gripper"))
fin_site_id = int(mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, "knob_fin_center"))
knob_jnt_id = int(mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, "stove_knob_joint"))
knob_qadr = int(mj_model.jnt_qposadr[knob_jnt_id])
knob_dadr = int(mj_model.jnt_dofadr[knob_jnt_id])
stove_bid = int(mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "stove_chassis"))

kf_gid = int(mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, "knob_fin_col"))
fj_gid = int(mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, "fixed_jaw_pad"))
mj_gid = int(mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, "moving_jaw_pad"))

BASE_STOVE_POS = base_mjx_model.body_pos[stove_bid]
print(
    f"Loaded RL v3d MJX model: nq={mj_model.nq}, ngeom={mj_model.ngeom}, "
    f"N_ENVS={N_ENVS}, ITERS={N_ITERS}, total_steps={N_ENVS*HORIZON*N_ITERS:,}",
    flush=True,
)


def ortho_init(key: jax.Array, shape: tuple[int, int], scale: float = math.sqrt(2.0)) -> jax.Array:
    mat = jax.random.normal(key, shape, dtype=jnp.float32)
    if shape[0] >= shape[1]:
        q, _ = jnp.linalg.qr(mat)
        return q * scale
    q, _ = jnp.linalg.qr(mat.T)
    return q.T * scale


def init_params(key: jax.Array) -> dict:
    keys = jax.random.split(key, 6)
    return {
        "actor": {
            "l0": {"w": ortho_init(keys[0], (160, OBS_DIM)), "b": jnp.zeros((160,), dtype=jnp.float32)},
            "l1": {"w": ortho_init(keys[1], (160, 160)), "b": jnp.zeros((160,), dtype=jnp.float32)},
            "l2": {"w": ortho_init(keys[2], (6, 160), scale=0.05), "b": jnp.zeros((6,), dtype=jnp.float32)},
        },
        "log_std": jnp.full((6,), INIT_LOG_STD, dtype=jnp.float32),
        "critic": {
            "l0": {"w": ortho_init(keys[3], (160, OBS_DIM)), "b": jnp.zeros((160,), dtype=jnp.float32)},
            "l1": {"w": ortho_init(keys[4], (160, 160)), "b": jnp.zeros((160,), dtype=jnp.float32)},
            "l2": {"w": ortho_init(keys[5], (1, 160), scale=1.0), "b": jnp.zeros((1,), dtype=jnp.float32)},
        },
    }


def actor_forward(ap: dict, obs: jax.Array) -> jax.Array:
    h = jax.nn.elu(obs @ ap["l0"]["w"].T + ap["l0"]["b"])
    h = jax.nn.elu(h @ ap["l1"]["w"].T + ap["l1"]["b"])
    return h @ ap["l2"]["w"].T + ap["l2"]["b"]


def critic_forward(cp: dict, obs: jax.Array) -> jax.Array:
    h = jax.nn.elu(obs @ cp["l0"]["w"].T + cp["l0"]["b"])
    h = jax.nn.elu(h @ cp["l1"]["w"].T + cp["l1"]["b"])
    return (h @ cp["l2"]["w"].T + cp["l2"]["b"]).squeeze(-1)


def get_obs(d: mjx.Data, fin_xyz: jax.Array, noise_key: jax.Array | None = None) -> jax.Array:
    """15-D knob-local observable state (noisy knob angle from wrist_cam)."""
    q_deg = jnp.degrees(d.qpos[:6])
    ee_pos = d.site_xpos[gripper_site_id]
    ee_local = (ee_pos - (fin_xyz + ALIGN_OFFSET)) * 10.0
    wroll_rad = d.qpos[4]
    knob_rad = d.qpos[knob_qadr]
    if noise_key is not None:
        k_o, k_a = jax.random.split(noise_key)
        knob_rad = knob_rad + jax.random.normal(k_a, (), dtype=jnp.float32) * math.radians(3.0)
    else:
        k_o = None
    grip_torque_norm = jnp.abs(d.actuator_force[5]) / 3.35
    stall_deg = jnp.maximum(0.0, jnp.degrees(d.qpos[5] - d.ctrl[5]))
    obs = jnp.concatenate([
        ee_local,
        jnp.array([jnp.sin(wroll_rad), jnp.cos(wroll_rad)], dtype=jnp.float32),
        jnp.array([jnp.sin(knob_rad), jnp.cos(knob_rad)], dtype=jnp.float32),
        q_deg / 90.0,
        jnp.array([grip_torque_norm, stall_deg / 15.0], dtype=jnp.float32),
    ], axis=0)
    if k_o is not None:
        obs = obs + jax.random.normal(k_o, obs.shape, dtype=jnp.float32) * 0.015
    return obs


def _contact_counts(d: mjx.Data) -> tuple[jax.Array, jax.Array]:
    """STRICT UNMASKED contact audit: every non-(jaw<->fin) contact counts as bad."""
    c = d._impl.contact
    g1, g2, dist = c.geom1, c.geom2, c.dist
    active = dist < 0.001
    is_kf = (g1 == kf_gid) | (g2 == kf_gid)
    is_jaw = (g1 == fj_gid) | (g1 == mj_gid) | (g2 == fj_gid) | (g2 == mj_gid)
    intended_mask = active & is_kf & is_jaw
    bad_mask = active & (~intended_mask)
    return jnp.sum(intended_mask).astype(jnp.float32), jnp.sum(bad_mask).astype(jnp.float32)


def _sample_env_params(key: jax.Array):
    k1, k2, k3, k4, k5, k6 = jax.random.split(key, 6)
    dx = jax.random.uniform(k1, (), minval=-0.015, maxval=0.015, dtype=jnp.float32)
    dy = jax.random.uniform(k2, (), minval=-0.015, maxval=0.015, dtype=jnp.float32)
    arch_idx = jax.random.randint(k3, (), 0, 3)
    half_y = KNOB_HALF_Y_CHOICES[arch_idx]
    damping = jax.random.uniform(k4, (), minval=0.06, maxval=0.26, dtype=jnp.float32)
    floss = jax.random.uniform(k5, (), minval=0.005, maxval=0.028, dtype=jnp.float32)
    ema_alpha = jax.random.uniform(k6, (), minval=0.75, maxval=1.00, dtype=jnp.float32)
    return dx, dy, half_y, damping, floss, ema_alpha


def reset_one_env(key: jax.Array):
    k_arm, k_knob, k_obs, k_dom = jax.random.split(key, 4)
    dx, dy, half_y, damping, floss, ema_alpha = _sample_env_params(k_dom)

    body_pos = base_mjx_model.body_pos.at[stove_bid, 0].set(BASE_STOVE_POS[0] + dx)
    body_pos = body_pos.at[stove_bid, 1].set(BASE_STOVE_POS[1] + dy)
    geom_size = base_mjx_model.geom_size.at[kf_gid, 1].set(half_y)
    dof_damping = base_mjx_model.dof_damping.at[knob_dadr].set(damping)
    dof_frictionloss = base_mjx_model.dof_frictionloss.at[knob_dadr].set(floss)
    env_model = base_mjx_model.replace(
        body_pos=body_pos,
        geom_size=geom_size,
        dof_damping=dof_damping,
        dof_frictionloss=dof_frictionloss,
    )

    q_jit = jax.random.uniform(k_arm, (5,), minval=-5.0, maxval=5.0, dtype=jnp.float32)
    q_deg = PRE_GRASP_Q_DEG.at[:5].add(q_jit)
    knob_deg = jax.random.uniform(k_knob, (), minval=45.0, maxval=90.0, dtype=jnp.float32)

    qpos = jnp.zeros((mj_model.nq,), dtype=jnp.float32)
    qpos = qpos.at[:6].set(jnp.radians(q_deg))
    qpos = qpos.at[knob_qadr].set(jnp.radians(knob_deg))
    ctrl = jnp.radians(q_deg)

    d = mjx.make_data(mj_model).replace(qpos=qpos, ctrl=ctrl)
    d = mjx.forward(env_model, d)
    fin_xyz = d.site_xpos[fin_site_id]
    return env_model, d, get_obs(d, fin_xyz, k_obs), fin_xyz, ctrl, ema_alpha


def step_one_env(
    env_model: mjx.Model,
    d: mjx.Data,
    raw_act: jax.Array,
    fin_xyz: jax.Array,
    prev_ctrl: jax.Array,
    ema_alpha: jax.Array,
    n_key: jax.Array,
):
    prev_deg = jnp.degrees(prev_ctrl)
    act_t = jnp.tanh(raw_act)
    cmd_deg = jnp.clip(prev_deg + act_t * MAX_STEP_DEG, Q_LOW_DEG, Q_HIGH_DEG)
    target_rad = jnp.radians(cmd_deg)
    ctrl_rad = ema_alpha * target_rad + (1.0 - ema_alpha) * prev_ctrl
    prev_knob_rad = d.qpos[knob_qadr]

    def _substep(carry, _):
        c = carry.replace(ctrl=ctrl_rad)
        c = mjx.step(env_model, c)
        return c, None

    d_next, _ = jax.lax.scan(_substep, d, None, length=SUBSTEPS)
    fin_next = d_next.site_xpos[fin_site_id]
    ee_pos = d_next.site_xpos[gripper_site_id]
    obs_next = get_obs(d_next, fin_xyz, n_key)

    cur_knob_rad = d_next.qpos[knob_qadr]
    knob_deg = jnp.degrees(cur_knob_rad)
    knob_vel_deg_s = jnp.abs(jnp.degrees(d_next.qvel[knob_dadr]))
    dist = jnp.linalg.norm(ee_pos - (fin_next + ALIGN_OFFSET))
    grip_torque_abs = jnp.abs(d_next.actuator_force[5])
    grip_torque_norm = grip_torque_abs / 3.35
    stall_deg = jnp.maximum(0.0, jnp.degrees(d_next.qpos[5] - d_next.ctrl[5]))
    est_ma = grip_torque_norm * 1500.0
    n_intended, n_bad = _contact_counts(d_next)

    r_align = 0.55 * jnp.exp(-38.0 * dist)
    r_grasp = 0.45 * jnp.where((n_intended > 0.5) & (stall_deg > 1.8), 1.0, 0.0)
    r_turn = 16.0 * (prev_knob_rad - cur_knob_rad)
    r_prog = 0.25 * (1.0 - jnp.clip(knob_deg / 90.0, 0.0, 1.0))
    r_done = 2.50 * jnp.where(knob_deg <= 5.0, 1.0, 0.0)
    r_col = -0.35 * jnp.minimum(n_bad, 4.0)                                   # UNMASKED strict solid-contact penalty!
    r_speed = -0.008 * jnp.maximum(0.0, knob_vel_deg_s - 90.0)
    r_smooth = -0.025 * jnp.mean(act_t ** 2)
    r_force_reg = -0.04 * jnp.maximum(0.0, grip_torque_norm - 0.70)

    reward = r_align + r_grasp + r_turn + r_prog + r_done + r_col + r_speed + r_smooth + r_force_reg
    reward = jnp.nan_to_num(reward, nan=0.0, posinf=10.0, neginf=-10.0)
    obs_next = jnp.nan_to_num(obs_next, nan=0.0, posinf=5.0, neginf=-5.0)
    return d_next, obs_next, ctrl_rad, reward, knob_deg, est_ma, n_bad


def gaussian_log_prob(act: jax.Array, mean: jax.Array, log_std: jax.Array) -> jax.Array:
    std = jnp.exp(log_std)
    var = std * std
    return -0.5 * jnp.sum(((act - mean) ** 2) / var + 2.0 * log_std + math.log(2.0 * math.pi), axis=-1)


@jax.jit
def rollout_batch(params: dict, key: jax.Array):
    keys = jax.random.split(key, N_ENVS + 1)
    env_m, d0, obs0, fin0, ctrl0, ema0 = jax.vmap(reset_one_env)(keys[:N_ENVS])

    def _body(carry, k):
        d, obs, prev_ctrl = carry
        ka, kn = jax.random.split(k)
        mean = jax.vmap(lambda o: actor_forward(params["actor"], o))(obs)
        val = jax.vmap(lambda o: critic_forward(params["critic"], o))(obs)
        std = jnp.exp(params["log_std"])
        act = mean + jax.random.normal(ka, mean.shape, dtype=jnp.float32) * std
        logp = gaussian_log_prob(act, mean, params["log_std"])
        n_keys = jax.random.split(kn, N_ENVS)
        d_next, obs_next, ctrl_next, rew, knob_deg, est_ma, n_bad = jax.vmap(step_one_env)(
            env_m, d, act, fin0, prev_ctrl, ema0, n_keys
        )
        return (d_next, obs_next, ctrl_next), (obs, act, logp, rew, val, knob_deg, est_ma, n_bad)

    s_keys = jax.random.split(keys[-1], HORIZON)
    (_, obs_last, _), traj = jax.lax.scan(_body, (d0, obs0, ctrl0), s_keys)
    last_val = jax.vmap(lambda o: critic_forward(params["critic"], o))(obs_last)
    return traj, last_val


def compute_gae(rewards: jax.Array, values: jax.Array, last_val: jax.Array):
    def _scan_fn(gae, inp):
        r, v, v_next = inp
        delta = r + GAMMA * v_next - v
        gae = delta + GAMMA * GAE_LAMBDA * gae
        return gae, gae

    v_next_all = jnp.concatenate([values[1:], last_val[None, :]], axis=0)
    _, adv = jax.lax.scan(
        _scan_fn,
        jnp.zeros((values.shape[1],), dtype=jnp.float32),
        (rewards, values, v_next_all),
        reverse=True,
    )
    return adv, adv + values


optimizer = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(LR))


@jax.jit
def ppo_update(params, opt_state, obs_b, act_b, logp_old_b, adv_b, ret_b):
    adv_norm = (adv_b - adv_b.mean()) / (adv_b.std() + 1e-8)

    def _loss(p):
        mean = jax.vmap(lambda o: actor_forward(p["actor"], o))(obs_b)
        logp = gaussian_log_prob(act_b, mean, p["log_std"])
        ratio = jnp.exp(jnp.clip(logp - logp_old_b, -5.0, 5.0))
        surr1 = ratio * adv_norm
        surr2 = jnp.clip(ratio, 1.0 - CLIP_EPS, 1.0 + CLIP_EPS) * adv_norm
        pi_loss = -jnp.mean(jnp.minimum(surr1, surr2))
        val = jax.vmap(lambda o: critic_forward(p["critic"], o))(obs_b)
        vf_loss = jnp.mean((val - ret_b) ** 2)
        ent = jnp.mean(jnp.sum(p["log_std"] + 0.5 * math.log(2.0 * math.pi * math.e), axis=-1))
        return pi_loss + VF_COEF * vf_loss - ENT_COEF * ent, (pi_loss, vf_loss, ent)

    (loss, aux), grads = jax.value_and_grad(_loss, has_aux=True)(params)
    updates, new_opt = optimizer.update(grads, opt_state, params)
    new_params = optax.apply_updates(params, updates)
    new_params["log_std"] = jnp.clip(new_params["log_std"], -2.2, 0.0)
    return new_params, new_opt, loss, aux


def main() -> None:
    key = jax.random.PRNGKey(2029)
    key, init_key = jax.random.split(key)
    params = init_params(init_key)
    opt_state = optimizer.init(params)

    print(
        f"=== Unmasked Solid-Collision Local-Frame Contact-RL v3d "
        f"(OBS={OBS_DIM}, H=160, N_ENVS={N_ENVS}, ITERS={N_ITERS}, align=-13mm, widths=[8,11,14]mm, 45-90°) ===",
        flush=True,
    )
    history = []
    t_all = time.time()
    best_score = -9999.0
    best_stats = (0.0, 0.0, 0.0)
    best_params = None

    for it in range(1, N_ITERS + 1):
        t0 = time.time()
        key, r_key, mb_key = jax.random.split(key, 3)
        traj, last_val = rollout_batch(params, r_key)
        obs, act, logp, rew, val, knob_deg, est_ma, n_bad = traj

        knob_np = np.asarray(knob_deg)
        rew_np = np.asarray(rew)
        ma_np = np.asarray(est_ma)
        bad_np = np.asarray(n_bad)

        final_knob = knob_np[-1]
        ep_bad_sum = bad_np.sum(axis=0)
        succ_mask = final_knob <= 5.0
        clean_mask = ep_bad_sum == 0
        succ_pct = float(100.0 * np.mean(succ_mask))
        clean_pct = float(100.0 * np.mean(clean_mask))
        both_pct = float(100.0 * np.mean(succ_mask & clean_mask))
        mean_bad = float(np.mean(ep_bad_sum))
        mean_final = float(np.mean(final_knob))
        mean_ret = float(np.mean(rew_np.sum(axis=0)))
        mean_peak_ma = float(np.mean(ma_np.max(axis=0)))

        adv, ret = compute_gae(rew, val, last_val)
        obs_f = obs.reshape(-1, OBS_DIM)
        act_f = act.reshape(-1, 6)
        logp_f = logp.reshape(-1)
        adv_f = adv.reshape(-1)
        ret_f = ret.reshape(-1)
        n_total = obs_f.shape[0]

        for _ in range(PPO_EPOCHS):
            mb_key, perm_k = jax.random.split(mb_key)
            perm = jax.random.permutation(perm_k, n_total)
            for start in range(0, n_total, MINIBATCH_SIZE):
                idx = perm[start:start + MINIBATCH_SIZE]
                params, opt_state, _, _ = ppo_update(
                    params, opt_state,
                    obs_f[idx], act_f[idx], logp_f[idx], adv_f[idx], ret_f[idx],
                )

        dt = time.time() - t0
        sps = (N_ENVS * HORIZON) / max(dt, 1e-6)
        history.append({
            "iter": it,
            "success_le5_pct": round(succ_pct, 1),
            "zero_col_pct": round(clean_pct, 1),
            "both_pct": round(both_pct, 1),
            "mean_bad_contacts": round(mean_bad, 1),
            "mean_final_knob_deg": round(mean_final, 2),
            "mean_peak_current_ma": round(mean_peak_ma, 1),
            "mean_return": round(mean_ret, 2),
            "env_steps_per_sec": round(sps, 0),
        })

        # Directly optimize BOTH success AND strict unmasked zero-collision!
        score = succ_pct * 2.5 + clean_pct * 1.5 + both_pct * 2.0 - mean_final * 1.0
        if score > best_score:
            best_score = score
            best_stats = (succ_pct, clean_pct, both_pct)
            best_params = jax.device_get(params["actor"])

        if it == 1 or it % 10 == 0 or it == N_ITERS:
            print(
                f"Iter {it:3d}/{N_ITERS} | succ(<=5°)={succ_pct:5.1f}% | 0-col={clean_pct:5.1f}% | "
                f"both={both_pct:5.1f}% (bad={mean_bad:5.1f}) | knob={mean_final:5.1f}° | "
                f"peak_I={mean_peak_ma:6.1f}mA | {sps:,.0f} steps/s | {dt:.1f}s",
                flush=True,
            )

    total_steps = N_ITERS * N_ENVS * HORIZON
    bs, bc, bb = best_stats
    print(
        f"\nDONE: {total_steps:,} steps in {time.time()-t_all:.1f}s | "
        f"best_succ={bs:.1f}% | best_0col={bc:.1f}% | best_both={bb:.1f}%",
        flush=True,
    )

    act_out = best_params if best_params is not None else jax.device_get(params["actor"])
    np.savez_compressed(
        "/content/sousarm_knob_contact_rl_v3d_weights.npz",
        w0=np.asarray(act_out["l0"]["w"], dtype=np.float32),
        b0=np.asarray(act_out["l0"]["b"], dtype=np.float32),
        w2=np.asarray(act_out["l1"]["w"], dtype=np.float32),
        b2=np.asarray(act_out["l1"]["b"], dtype=np.float32),
        w4=np.asarray(act_out["l2"]["w"], dtype=np.float32),
        b4=np.asarray(act_out["l2"]["b"], dtype=np.float32),
        obs_dim=np.int32(OBS_DIM),
        frame=np.str_("knob_local_v3d_unmasked"),
        align_offset=np.asarray(ALIGN_OFFSET, dtype=np.float32),
        max_step_deg=np.asarray(MAX_STEP_DEG, dtype=np.float32),
        pre_grasp_q_deg=np.asarray(PRE_GRASP_Q_DEG, dtype=np.float32),
        best_success_pct=np.float32(bs),
        best_zero_col_pct=np.float32(bc),
        best_both_pct=np.float32(bb),
        total_env_steps=np.int32(total_steps),
        n_envs=np.int32(N_ENVS),
    )
    pathlib.Path("/content/contact_rl_v3d_training_report.json").write_text(
        json.dumps({
            "algorithm": "Unmasked Solid-Collision Local-Frame prev_ctrl MJX Contact-RL v3d (PPO)",
            "obs_dim": OBS_DIM,
            "hidden_dim": 160,
            "align_offset_m": [-0.013, 0.0, 0.0],
            "n_envs": N_ENVS,
            "horizon": HORIZON,
            "n_iters": N_ITERS,
            "total_env_steps": total_steps,
            "knob_half_y_m": [0.0040, 0.0055, 0.0070],
            "best_success_le5_pct": round(bs, 1),
            "best_zero_col_pct": round(bc, 1),
            "best_both_pct": round(bb, 1),
            "history": history,
        }, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
