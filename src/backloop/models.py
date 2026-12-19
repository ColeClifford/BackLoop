"""Strictly 1-step-only dataset collection and pure-JAX local transition models.

Every learned model in ``backloop`` — the 1-step feasibility classifier ``E_theta``,
the 8-mode backward & forward Mixture Density Networks ``q_psi`` / ``q_phi``, and
all learned baselines (``OneStepBC``, ``QuasimetricLoop``) — is trained on the exact
same 1-macro-step exploratory dataset with ZERO multi-hop trajectories and ZERO
shortest-path oracles.
"""
from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from backloop.envs import (
    AGENT_RADIUS,
    BOX_RADIUS,
    MACRO_MICRO_STEPS,
    MAX_MACRO_REACH,
    MAX_WALLS,
    PLANNING_TASKS,
    STATE_DIM,
    WALL_FEAT_DIM,
    PlanningTask,
    is_in_collision,
    run_sys1_macro,
    sample_episode,
    sample_valid_agent_xy,
    sample_valid_box_xy,
)


@dataclass(frozen=True)
class OneStepDataset:
    """Strictly 1-macro-step exploratory dataset (ZERO multi-hop trajectories, ZERO oracles)."""

    s_pre: np.ndarray        # (N, 5) float32
    s_target: np.ndarray     # (N, 5) float32
    s_post: np.ndarray       # (N, 5) float32
    walls: np.ndarray        # (N, MAX_WALLS, 5) float32
    feasible: np.ndarray     # (N,) float32 in {0, 1}
    task_ids: np.ndarray     # (N,) int32


def collect_one_step_dataset(
    n_snippets: int = 24_000,
    seed: int = 0,
    tasks: tuple[PlanningTask, ...] = PLANNING_TASKS,
) -> OneStepDataset:
    """Collect strictly 1-macro-step exploratory transitions across randomized task layouts.

    Every sample executes strictly ONE System-1 macro (<= 6 micro-steps) from a random valid
    ``s_pre`` toward a random local ``s_target`` within ``MAX_MACRO_REACH``, with hindsight
    labeling for both feasible (1.0) and blocked (0.0) transitions.
    """
    rng = np.random.default_rng(seed)
    s_pre_list, s_tgt_list, s_post_list, walls_list, feas_list, tids = [], [], [], [], [], []

    for i in range(n_snippets):
        t_idx = i % len(tasks)
        task = tasks[t_idx]
        ep = sample_episode(task, rng)
        walls = ep.walls
        bon = 1.0 if task == "BlockedDoor" else 0.0

        if bon > 0.5:
            box_xy = ep.start[2:4].copy() if rng.random() < 0.6 else sample_valid_box_xy(rng, walls)
            if rng.random() < 0.5:
                cand = np.clip(box_xy + rng.uniform(-0.48, 0.48, size=(2,)).astype(np.float32), -0.88, 0.88)
                if (not is_in_collision(cand, walls, margin=AGENT_RADIUS + 0.01)) and (
                    max(abs(float(cand[0] - box_xy[0])), abs(float(cand[1] - box_xy[1])))
                    > (AGENT_RADIUS + BOX_RADIUS + 0.01)
                ):
                    agent_xy = cand
                else:
                    agent_xy = sample_valid_agent_xy(rng, walls, box_xy)
            else:
                agent_xy = sample_valid_agent_xy(rng, walls, box_xy)
        else:
            box_xy = np.zeros(2, dtype=np.float32)
            active_w = np.where(walls[:, 4] > 0.5)[0]
            if len(active_w) > 0 and rng.random() < 0.50:
                wi = int(rng.choice(active_w))
                wc = walls[wi, :2]
                wh = walls[wi, 2:4]
                cand = np.clip(wc + rng.uniform(-wh - 0.35, wh + 0.35).astype(np.float32), -0.88, 0.88)
                if not is_in_collision(cand, walls, margin=AGENT_RADIUS + 0.01):
                    agent_xy = cand
                else:
                    agent_xy = sample_valid_agent_xy(rng, walls, None)
            else:
                agent_xy = sample_valid_agent_xy(rng, walls, None)

        s_pre = np.array([agent_xy[0], agent_xy[1], box_xy[0], box_xy[1], bon], dtype=np.float32)

        if bon > 0.5 and rng.random() < 0.38:
            ang = float(rng.uniform(-np.pi, np.pi))
            rad = float(rng.uniform(0.20, 0.48))
            tgt_box = np.clip(box_xy + rad * np.array([np.cos(ang), np.sin(ang)], dtype=np.float32), -0.80, 0.80)
            if rng.random() < 0.72:
                tgt_agent = np.clip(
                    tgt_box - (AGENT_RADIUS + BOX_RADIUS + 0.04) * np.array([np.cos(ang), np.sin(ang)], dtype=np.float32),
                    -0.88,
                    0.88,
                )
            else:
                tgt_agent = np.clip(agent_xy + rng.uniform(-0.55, 0.55, size=(2,)).astype(np.float32), -0.88, 0.88)
        else:
            ang = float(rng.uniform(-np.pi, np.pi))
            rad = float(rng.uniform(0.14, MAX_MACRO_REACH))
            tgt_agent = np.clip(agent_xy + rad * np.array([np.cos(ang), np.sin(ang)], dtype=np.float32), -0.88, 0.88)
            tgt_box = box_xy.copy()

        s_tgt = np.array([tgt_agent[0], tgt_agent[1], tgt_box[0], tgt_box[1], bon], dtype=np.float32)
        s_post, _ = run_sys1_macro(s_pre, s_tgt, walls, max_micro=MACRO_MICRO_STEPS)

        a_err = float(np.linalg.norm(s_post[0:2] - s_tgt[0:2]))
        b_err = float(np.linalg.norm(s_post[2:4] - s_tgt[2:4])) if bon > 0.5 else 0.0
        want_box = bon > 0.5 and float(np.linalg.norm(s_tgt[2:4] - s_pre[2:4])) > 0.08
        ok = (b_err < 0.14 and a_err < 0.30) if want_box else (a_err < 0.11 and b_err < 0.12)

        s_pre_list.append(s_pre)
        s_tgt_list.append(s_tgt)
        s_post_list.append(s_post)
        walls_list.append(walls)
        feas_list.append(1.0 if ok else 0.0)
        tids.append(t_idx)

        if (not ok) and float(np.linalg.norm(s_post[:4] - s_pre[:4])) > 0.12:
            s_pre_list.append(s_pre)
            s_tgt_list.append(s_post)
            s_post_list.append(s_post)
            walls_list.append(walls)
            feas_list.append(1.0)
            tids.append(t_idx)

    return OneStepDataset(
        s_pre=np.stack(s_pre_list, axis=0).astype(np.float32),
        s_target=np.stack(s_tgt_list, axis=0).astype(np.float32),
        s_post=np.stack(s_post_list, axis=0).astype(np.float32),
        walls=np.stack(walls_list, axis=0).astype(np.float32),
        feasible=np.asarray(feas_list, dtype=np.float32),
        task_ids=np.asarray(tids, dtype=np.int32),
    )


# ---------------------------------------------------------------------------
# Pure-JAX Feature Encoders, MLPs, and Adam Optimizers
# ---------------------------------------------------------------------------


def pair_features_jax(s_i: jnp.ndarray, s_j: jnp.ndarray, walls: jnp.ndarray) -> jnp.ndarray:
    """Geometric pair features ``(s_i, s_j, walls)`` for 1-step local feasibility and quasimetrics."""
    diff = s_j[..., :4] - s_i[..., :4]
    a_dist = jnp.sqrt(jnp.sum(diff[..., :2] ** 2, axis=-1, keepdims=True) + 1e-6)
    b_dist = jnp.sqrt(jnp.sum(diff[..., 2:4] ** 2, axis=-1, keepdims=True) + 1e-6) * s_i[..., 4:5]
    a_to_b_i = (s_i[..., 2:4] - s_i[..., 0:2]) * s_i[..., 4:5]
    d_ab_i = jnp.sqrt(jnp.sum(a_to_b_i ** 2, axis=-1, keepdims=True) + 1e-6) * s_i[..., 4:5]
    mid_a = 0.5 * (s_i[..., 0:2] + s_j[..., 0:2])
    mid_b = 0.5 * (s_i[..., 2:4] + s_j[..., 2:4]) * s_i[..., 4:5]
    v_seg = s_j[..., 0:2] - s_i[..., 0:2]
    v_len2 = jnp.sum(v_seg ** 2, axis=-1, keepdims=True) + 1e-6
    t_proj = jnp.clip(jnp.sum((s_i[..., 2:4] - s_i[..., 0:2]) * v_seg, axis=-1, keepdims=True) / v_len2, 0.0, 1.0)
    closest_a = s_i[..., 0:2] + t_proj * v_seg
    seg_box_dist = jnp.sqrt(jnp.sum((closest_a - s_i[..., 2:4]) ** 2, axis=-1, keepdims=True) + 1e-6) * s_i[..., 4:5]
    w_flat = walls.reshape(walls.shape[:-2] + (MAX_WALLS * WALL_FEAT_DIM,))
    return jnp.concatenate(
        [s_i, s_j, diff, a_dist, b_dist, a_to_b_i, d_ab_i, mid_a, mid_b, seg_box_dist, w_flat],
        axis=-1,
    )


def base_pair_features_jax(s_i: jnp.ndarray, s_j: jnp.ndarray) -> jnp.ndarray:
    """Wall-free local transition features ``(s_i, s_j)`` for free-space, arena bounds, and crate physics (17 dims)."""
    diff = s_j[..., :4] - s_i[..., :4]
    a_dist = jnp.sqrt(jnp.sum(diff[..., :2] ** 2, axis=-1, keepdims=True) + 1e-6)
    b_dist = jnp.sqrt(jnp.sum(diff[..., 2:4] ** 2, axis=-1, keepdims=True) + 1e-6) * s_i[..., 4:5]
    a_to_b_i = (s_i[..., 2:4] - s_i[..., 0:2]) * s_i[..., 4:5]
    d_ab_i = jnp.sqrt(jnp.sum(a_to_b_i ** 2, axis=-1, keepdims=True) + 1e-6) * s_i[..., 4:5]
    v_seg = s_j[..., 0:2] - s_i[..., 0:2]
    v_len2 = jnp.sum(v_seg ** 2, axis=-1, keepdims=True) + 1e-6
    t_proj = jnp.clip(jnp.sum((s_i[..., 2:4] - s_i[..., 0:2]) * v_seg, axis=-1, keepdims=True) / v_len2, 0.0, 1.0)
    closest_a = s_i[..., 0:2] + t_proj * v_seg
    seg_box_dist = jnp.sqrt(jnp.sum((closest_a - s_i[..., 2:4]) ** 2, axis=-1, keepdims=True) + 1e-6) * s_i[..., 4:5]
    abs_ai = jnp.abs(s_i[..., :2])
    abs_aj = jnp.abs(s_j[..., :2])
    abs_bj = jnp.abs(s_j[..., 2:4]) * s_i[..., 4:5]
    return jnp.concatenate(
        [diff, a_dist, b_dist, a_to_b_i, d_ab_i, seg_box_dist, abs_ai, abs_aj, abs_bj, s_i[..., 4:5]],
        axis=-1,
    )


def rel_wall_features_jax(s_i: jnp.ndarray, s_j: jnp.ndarray, walls: jnp.ndarray) -> jnp.ndarray:
    """Strictly translation- & permutation-invariant raw relative geometry per wall (17 dims, zero hand-crafted SDFs)."""
    wc = walls[..., :2]
    wh = walls[..., 2:4]
    ai = s_i[..., None, :2]
    aj = s_j[..., None, :2]
    bi = s_i[..., None, 2:4]
    bj = s_j[..., None, 2:4]
    bon = jnp.broadcast_to(s_i[..., None, 4:5], wc.shape[:-1] + (1,))
    rel_i = ai - wc
    rel_j = aj - wc
    rel_mid = 0.5 * (ai + aj) - wc
    da = jnp.broadcast_to(aj - ai, wc.shape)
    rel_bi = (bi - wc) * bon
    rel_bj = (bj - wc) * bon
    db = jnp.broadcast_to((bj - bi) * bon, wc.shape)
    return jnp.concatenate([rel_i, rel_j, rel_mid, da, wh, rel_bi, rel_bj, db, bon], axis=-1)


BASE_PAIR_DIM: int = 17
REL_WALL_DIM: int = 17
PAIR_FEAT_DIM: int = 5 + 5 + 4 + 1 + 1 + 2 + 1 + 2 + 2 + 1 + MAX_WALLS * WALL_FEAT_DIM  # 54
MDN_MODES: int = 8
MDN_IN_DIM: int = STATE_DIM + MAX_WALLS * WALL_FEAT_DIM  # 35
MDN_OUT_DIM: int = MDN_MODES * (1 + 4 + 4)


def init_mlp(key: jax.Array, dims: tuple[int, ...]) -> list[tuple[jax.Array, jax.Array]]:
    params = []
    keys = jax.random.split(key, len(dims) - 1)
    for k, (din, dout) in zip(keys, zip(dims[:-1], dims[1:])):
        w = jax.random.normal(k, (din, dout), jnp.float32) * jnp.sqrt(2.0 / float(din))
        b = jnp.zeros((dout,), jnp.float32)
        params.append((w, b))
    return params


def apply_mlp(params: list[tuple[jax.Array, jax.Array]], x: jnp.ndarray) -> jnp.ndarray:
    h = x
    for i, (w, b) in enumerate(params):
        h = h @ w + b
        if i < len(params) - 1:
            h = jax.nn.gelu(h)
    return h


def _adam_loop(params, loss_fn, idx_sampler, *, steps: int, lr: float):
    m = jax.tree.map(jnp.zeros_like, params)
    v = jax.tree.map(jnp.zeros_like, params)
    grad_fn = jax.jit(jax.value_and_grad(loss_fn))

    @jax.jit
    def _update(p, m_s, v_s, g, t):
        b1, b2, eps = 0.9, 0.999, 1e-8
        m_n = jax.tree.map(lambda ms, gi: b1 * ms + (1.0 - b1) * gi, m_s, g)
        v_n = jax.tree.map(lambda vs, gi: b2 * vs + (1.0 - b2) * (gi * gi), v_s, g)
        m_h = jax.tree.map(lambda mn: mn / (1.0 - b1 ** t), m_n)
        v_h = jax.tree.map(lambda vn: vn / (1.0 - b2 ** t), v_n)
        p_n = jax.tree.map(lambda pi, mh, vh: pi - lr * mh / (jnp.sqrt(vh) + eps), p, m_h, v_h)
        return p_n, m_n, v_n

    last_loss = 0.0
    for step_i in range(1, steps + 1):
        idx = idx_sampler()
        loss, grads = grad_fn(params, idx)
        params, m, v = _update(params, m, v, grads, jnp.float32(step_i))
        last_loss = float(loss)
    return params, last_loss


# ---------------------------------------------------------------------------
# Core Learned 1-Step Models (Feasibility E_theta, Backward & Forward MDNs)
# ---------------------------------------------------------------------------


def eval_feasibility_logprob_jax(params, s_i: jnp.ndarray, s_j: jnp.ndarray, walls: jnp.ndarray) -> jnp.ndarray:
    """Log-probability ``log E_theta(s_i, s_j | W) = log sigma(base) + sum_{active m} log sigma(wall_m)``."""
    log_p_base = jax.nn.log_sigmoid(apply_mlp(params["base"], base_pair_features_jax(s_i, s_j))[..., 0])
    w_logits = apply_mlp(params["wall"], rel_wall_features_jax(s_i, s_j, walls))[..., 0]
    active = walls[..., 4] > 0.5
    log_p_walls = jnp.sum(jnp.where(active, jax.nn.log_sigmoid(w_logits), 0.0), axis=-1)
    return log_p_base + log_p_walls


@jax.jit
def eval_feasibility_pairs_jax(params, s_i: jnp.ndarray, s_j: jnp.ndarray, walls: jnp.ndarray) -> jnp.ndarray:
    """Batch 1-step feasibility probabilities ``E_theta(s_i, s_j | walls) in [0, 1]``."""
    return jnp.exp(eval_feasibility_logprob_jax(params, s_i, s_j, walls))


def train_feasibility_net(ds: OneStepDataset, *, steps: int = 3000, seed: int = 0):
    """Train factorized 1-step critic ``E_theta(s_i, s_j | walls)`` (permutation-invariant over walls;
    per-wall factor is strictly translation-invariant while ``base`` encodes fixed arena bounds).
    """
    s_pre = jnp.asarray(ds.s_pre)
    s_tgt = jnp.asarray(ds.s_target)
    walls = jnp.asarray(ds.walls)
    feas = jnp.asarray(ds.feasible)
    pos_idx = np.where(ds.feasible > 0.5)[0]
    neg_idx = np.where(ds.feasible <= 0.5)[0]
    if len(pos_idx) == 0 and len(neg_idx) == 0:
        raise ValueError("OneStepDataset is empty.")
    k1, k2 = jax.random.split(jax.random.PRNGKey(seed))
    params = {
        "base": init_mlp(k1, (BASE_PAIR_DIM, 128, 128, 1)),
        "wall": init_mlp(k2, (REL_WALL_DIM, 160, 160, 1)),
    }
    rng = np.random.default_rng(seed)

    def loss_fn(p, idx):
        si, sj, w, y = s_pre[idx], s_tgt[idx], walls[idx], feas[idx]
        log_p = eval_feasibility_logprob_jax(p, si, sj, w)
        prob = jnp.clip(jnp.exp(log_p), 1e-6, 1.0 - 1e-6)
        bce = -(y * log_p + (1.0 - y) * jnp.log1p(-prob))
        weight = jnp.where(y > 0.5, 1.0, 1.5)
        return jnp.mean(weight * bce)

    def _sample():
        if len(pos_idx) > 0 and len(neg_idx) > 0:
            return np.concatenate([
                pos_idx[rng.integers(0, len(pos_idx), size=(128,))],
                neg_idx[rng.integers(0, len(neg_idx), size=(128,))],
            ])
        pool = pos_idx if len(pos_idx) > 0 else neg_idx
        return pool[rng.integers(0, len(pool), size=(256,))]

    return _adam_loop(params, loss_fn, _sample, steps=steps, lr=2.5e-3)


@jax.jit
def eval_feasibility_matrix_jax(params, nodes: jnp.ndarray, walls: jnp.ndarray) -> jnp.ndarray:
    """Vectorized 1-step feasibility matrix ``E[i, j] = P(1-hop s_i -> s_j | walls)`` over N clouds."""
    n = nodes.shape[0]
    n_walls = walls.shape[0]
    si = jnp.broadcast_to(nodes[:, None, :], (n, n, STATE_DIM))
    sj = jnp.broadcast_to(nodes[None, :, :], (n, n, STATE_DIM))
    w = jnp.broadcast_to(walls[None, None, :, :], (n, n, n_walls, WALL_FEAT_DIM))
    probs = jnp.exp(eval_feasibility_logprob_jax(params, si, sj, w))
    da = jnp.sqrt(jnp.sum((sj[..., :2] - si[..., :2]) ** 2, axis=-1) + 1e-6)
    db = jnp.sqrt(jnp.sum((sj[..., 2:4] - si[..., 2:4]) ** 2, axis=-1) + 1e-6) * si[..., 4]
    local_ok = (da <= MAX_MACRO_REACH + 0.05) & (db <= 0.55)
    probs = jnp.where(local_ok, probs, 0.0)
    return probs * (1.0 - jnp.eye(n, dtype=jnp.float32))


def mdn_unpack(raw: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    prefix = raw.shape[:-1]
    logits = raw[..., :MDN_MODES]
    rest = raw[..., MDN_MODES:].reshape(prefix + (MDN_MODES, 8))
    d_means = jnp.tanh(rest[..., :4]) * 0.65
    stds = jax.nn.softplus(rest[..., 4:]) + 0.035
    return logits, d_means, stds


def _train_directional_mdn(
    ds: OneStepDataset, *, direction: str, steps: int = 2600, seed: int = 0
):
    if direction not in {"backward", "forward"}:
        raise ValueError(f"direction must be 'backward' or 'forward', got {direction!r}")
    move_mag = np.linalg.norm(ds.s_post[:, :4] - ds.s_pre[:, :4], axis=1)
    mask = (ds.feasible > 0.5) & (move_mag > 0.08)
    if not np.any(mask):
        raise ValueError("No feasible moving transitions found in OneStepDataset.")
    s_src = jnp.asarray(ds.s_post[mask] if direction == "backward" else ds.s_pre[mask], jnp.float32)
    s_dst = jnp.asarray(ds.s_pre[mask] if direction == "backward" else ds.s_post[mask], jnp.float32)
    walls = jnp.asarray(ds.walls[mask], jnp.float32)
    box_moved = (ds.s_pre[mask, 4] > 0.5) & (np.linalg.norm(ds.s_post[mask, 2:4] - ds.s_pre[mask, 2:4], axis=1) > 0.08)
    push_idx = np.where(box_moved)[0]
    all_idx = np.arange(int(s_src.shape[0]))
    params = init_mlp(jax.random.PRNGKey(seed), (MDN_IN_DIM, 208, 208, MDN_OUT_DIM))
    rng = np.random.default_rng(seed)

    def loss_fn(p, idx):
        src = s_src[idx]
        dst = s_dst[idx]
        w = walls[idx].reshape(-1, MAX_WALLS * WALL_FEAT_DIM)
        logits, d_means, stds = mdn_unpack(apply_mlp(p, jnp.concatenate([src, w], axis=-1)))
        bon = src[:, 4:5]
        mask_dim = jnp.concatenate([jnp.ones_like(bon), jnp.ones_like(bon), bon, bon], axis=-1)
        target_delta = (dst[:, :4] - src[:, :4]) * mask_dim
        log_pi = jax.nn.log_softmax(logits, axis=-1)
        diff = (target_delta[:, None, :] - d_means) * mask_dim[:, None, :]
        log_gauss = -0.5 * ((diff / stds) ** 2 + 2.0 * jnp.log(stds) + jnp.log(2.0 * jnp.pi))
        log_gauss = jnp.sum(log_gauss * mask_dim[:, None, :], axis=-1)
        nll = -jax.scipy.special.logsumexp(log_pi + log_gauss, axis=-1)
        pi = jnp.exp(log_pi)
        ent = -jnp.sum(pi * log_pi, axis=-1)
        return jnp.mean(nll - 0.05 * ent)

    def _sample():
        # Oversample rare crate-push transitions when training the forward proposer so
        # forward rollouts in BlockedDoor discover sideways crate displacements reliably.
        if direction == "forward" and len(push_idx) > 0:
            return np.concatenate([
                all_idx[rng.integers(0, len(all_idx), size=(192,))],
                push_idx[rng.integers(0, len(push_idx), size=(64,))],
            ])
        return all_idx[rng.integers(0, len(all_idx), size=(256,))]

    return _adam_loop(params, loss_fn, _sample, steps=steps, lr=2.5e-3)


def train_backward_mdn(ds: OneStepDataset, *, steps: int = 2600, seed: int = 0):
    """Train 8-mode backward 1-step proposer ``q_psi(s_pre | s_post, walls)``."""
    return _train_directional_mdn(ds, direction="backward", steps=steps, seed=seed)


def train_forward_mdn(ds: OneStepDataset, *, steps: int = 2600, seed: int = 0):
    """Train 8-mode forward 1-step proposer ``q_phi(s_post | s_pre, walls)``."""
    return _train_directional_mdn(ds, direction="forward", steps=steps, seed=seed)


@jax.jit
def propose_mdn_modes_jax(params, states: jnp.ndarray, walls: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Vectorized 8-mode 1-step proposals for a batch of states ``(F, 5)``."""
    f = states.shape[0]
    w_rep = jnp.broadcast_to(walls.reshape(1, MAX_WALLS * WALL_FEAT_DIM), (f, MAX_WALLS * WALL_FEAT_DIM))
    logits, d_means, stds = mdn_unpack(apply_mlp(params, jnp.concatenate([states, w_rep], axis=-1)))
    probs = jax.nn.softmax(logits, axis=-1)
    bon = states[:, 4:5]
    mask_dim = jnp.concatenate([jnp.ones_like(bon), jnp.ones_like(bon), bon, bon], axis=-1)[:, None, :]
    raw4 = states[:, None, :4] + d_means * mask_dim
    cand_a = jnp.clip(raw4[..., :2], -0.88, 0.88)
    cand_b = jnp.clip(raw4[..., 2:4], -0.80, 0.80)
    bon_rep = jnp.broadcast_to(bon[:, None, :], (f, MDN_MODES, 1))
    return jnp.concatenate([cand_a, cand_b, bon_rep], axis=-1), probs, stds


# ---------------------------------------------------------------------------
# Learned Baselines (Trained Strictly on the Exact Same 1-Step Dataset)
# ---------------------------------------------------------------------------


def train_one_step_bc(ds: OneStepDataset, *, steps: int = 1600, seed: int = 0):
    """Unlooped K=1 goal-conditioned 1-step behavior cloning baseline."""
    pos_mask = ds.feasible > 0.5
    if not np.any(pos_mask):
        raise ValueError("No feasible transitions found in OneStepDataset for OneStepBC.")
    s_pre = jnp.asarray(ds.s_pre[pos_mask])
    s_post = jnp.asarray(ds.s_post[pos_mask])
    walls = jnp.asarray(ds.walls[pos_mask])
    params = init_mlp(jax.random.PRNGKey(seed), (5 + 2 + MAX_WALLS * WALL_FEAT_DIM, 160, 160, 4))
    rng = np.random.default_rng(seed)

    def loss_fn(p, idx):
        sp, sg = s_pre[idx], s_post[idx]
        w = walls[idx].reshape(-1, MAX_WALLS * WALL_FEAT_DIM)
        pred_delta = apply_mlp(p, jnp.concatenate([sp, sg[:, :2], w], axis=-1))
        return jnp.mean((pred_delta - (sg[:, :4] - sp[:, :4])) ** 2)

    return _adam_loop(params, loss_fn, lambda: rng.integers(0, int(s_pre.shape[0]), size=(256,)), steps=steps, lr=3e-3)


def quasimetric_dist_jax(params, si: jnp.ndarray, sj: jnp.ndarray, w: jnp.ndarray) -> jnp.ndarray:
    """Continuous learned 1-step quasimetric ``d_theta(s_i, s_j | walls) >= 0`` with ``d(s, s) ≈ 0``."""
    bon = si[..., 4:5]
    mask_dim = jnp.concatenate([jnp.ones_like(bon), jnp.ones_like(bon), bon, bon], axis=-1)
    base_dist = jnp.sqrt(jnp.sum(((sj[..., :4] - si[..., :4]) * mask_dim) ** 2, axis=-1) + 1e-8)
    raw = apply_mlp(params, pair_features_jax(si, sj, w))[..., 0]
    return base_dist * (0.5 + jax.nn.softplus(raw))


def train_quasimetric(ds: OneStepDataset, *, steps: int = 2400, seed: int = 0):
    """Continuous learned 1-step quasimetric potential ``d_theta(s_i, s_j | walls)`` baseline.

    Trained strictly on the same 1-step dataset with ``d(s, s) ≈ 0``, travel-distance
    targets on feasible 1-step transitions, high penalty on blocked transitions, and
    midpoint triangle-inequality regularization.
    """
    s_pre = jnp.asarray(ds.s_pre)
    s_tgt = jnp.asarray(ds.s_target)
    walls = jnp.asarray(ds.walls)
    feas = jnp.asarray(ds.feasible)
    pos_idx = np.where(ds.feasible > 0.5)[0]
    neg_idx = np.where(ds.feasible <= 0.5)[0]
    if len(pos_idx) == 0 and len(neg_idx) == 0:
        raise ValueError("OneStepDataset is empty.")
    params = init_mlp(jax.random.PRNGKey(seed), (PAIR_FEAT_DIM, 192, 192, 1))
    rng = np.random.default_rng(seed)

    def loss_fn(p, idx):
        si, sj, w, y = s_pre[idx], s_tgt[idx], walls[idx], feas[idx]
        d_ij = quasimetric_dist_jax(p, si, sj, w)
        bon = si[:, 4:5]
        mask_dim = jnp.concatenate([jnp.ones_like(bon), jnp.ones_like(bon), bon, bon], axis=-1)
        step_dist = jnp.sqrt(jnp.sum(((sj[:, :4] - si[:, :4]) * mask_dim) ** 2, axis=-1) + 1e-8)
        pos_loss = y * ((d_ij - step_dist) ** 2)
        neg_loss = (1.0 - y) * (jax.nn.relu((step_dist + 2.0) - d_ij) ** 2)
        sm = 0.5 * (si + sj)
        sm = sm.at[:, 4].set(si[:, 4])
        tri_loss = jax.nn.relu(d_ij - (quasimetric_dist_jax(p, si, sm, w) + quasimetric_dist_jax(p, sm, sj, w))) ** 2
        return jnp.mean(pos_loss + 1.5 * neg_loss + 0.25 * tri_loss)

    def _sample():
        if len(pos_idx) > 0 and len(neg_idx) > 0:
            return np.concatenate([
                pos_idx[rng.integers(0, len(pos_idx), size=(128,))],
                neg_idx[rng.integers(0, len(neg_idx), size=(128,))],
            ])
        pool = pos_idx if len(pos_idx) > 0 else neg_idx
        return pool[rng.integers(0, len(pool), size=(256,))]

    return _adam_loop(params, loss_fn, _sample, steps=steps, lr=2.5e-3)
