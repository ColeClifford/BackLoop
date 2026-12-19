"""Standard continuous-space planning environments and local System-1 controller.

All six benchmarks share a unified 5D continuous state ``s = (ax, ay, bx, by, box_on)``
inside ``[-1, 1]^2`` with solid axis-aligned walls (padded to ``MAX_WALLS = 6``) and
optional movable square-crate physics:

  1. ``OpenGoal``     (1-2 hops) — open arena sanity check & early-exit baseline.
  2. ``TwoRooms``     (2-3 hops) — randomized dividing wall with single doorway.
  3. ``FourRooms``    (3-5 hops) — classic 4-quadrant maze with 4 randomized doorways
                                   (start and goal in diagonally opposite rooms).
  4. ``SlalomBaffle`` (4-6 hops) — staggered double-baffle S/Z-curve corridor requiring
                                   alternating detours around two opposing walls.
  5. ``UBarrier``     (4-5 hops) — classic concave bug-trap pocket requiring moving away
                                   from the goal before wrapping around either wing.
  6. ``BlockedDoor``  (4-6 hops) — 4D relational manipulation + navigation: a solid square
                                   crate wider than the doorway plugs the gap; pushing East
                                   jams it against the jambs, requiring a sideways push before
                                   crossing into Room 2.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

PlanningTask = Literal[
    "OpenGoal",
    "TwoRooms",
    "FourRooms",
    "SlalomBaffle",
    "UBarrier",
    "BlockedDoor",
]

PLANNING_TASKS: tuple[PlanningTask, ...] = (
    "OpenGoal",
    "TwoRooms",
    "FourRooms",
    "SlalomBaffle",
    "UBarrier",
    "BlockedDoor",
)

ARENA_BOUND: float = 1.0
AGENT_RADIUS: float = 0.04
BOX_RADIUS: float = 0.18       # half-extent of square crate (width 0.36 > door opening 0.24)
GOAL_RADIUS: float = 0.14
MAX_STEP: float = 0.20
SUBSTEPS: int = 4
MAX_WALLS: int = 6             # supports up to 6 active AABB wall segments (e.g. FourRooms)
WALL_FEAT_DIM: int = 5         # (cx, cy, hx, hy, active)
STATE_DIM: int = 5             # (agent_x, agent_y, box_x, box_y, box_on)
MACRO_MICRO_STEPS: int = 6     # fast System-1 micro-steps per System-2 macro-hop
MAX_MACRO_REACH: float = 0.62


@dataclass(frozen=True)
class PlanningEpisode:
    """Single continuous planning episode in unified 5D state."""

    task: PlanningTask
    start: np.ndarray        # (5,) float32: (ax, ay, bx, by, box_on)
    goal_xy: np.ndarray      # (2,) float32: target agent position
    walls: np.ndarray        # (MAX_WALLS, 5) float32
    door_xy: np.ndarray      # (2,) float32: diagnostic metadata only (never fed to planners)


# ---------------------------------------------------------------------------
# Continuous Physics (Walls + Solid Movable Square Crate)
# ---------------------------------------------------------------------------


def clip_action_l2(action: np.ndarray) -> np.ndarray:
    a = np.asarray(action, dtype=np.float32)
    norm = float(np.linalg.norm(a))
    if norm > 1.0:
        a = a / norm
    return a


def is_in_collision(pos: np.ndarray, walls: np.ndarray, margin: float = AGENT_RADIUS) -> bool:
    x, y = float(pos[0]), float(pos[1])
    lim = ARENA_BOUND - margin
    if abs(x) > lim or abs(y) > lim:
        return True
    for i in range(walls.shape[0]):
        if walls[i, 4] < 0.5:
            continue
        cx, cy = float(walls[i, 0]), float(walls[i, 1])
        ehx = float(walls[i, 2]) + margin
        ehy = float(walls[i, 3]) + margin
        if abs(x - cx) < ehx and abs(y - cy) < ehy:
            return True
    return False


def _resolve_aabb_collisions(pos: np.ndarray, walls: np.ndarray, radius: float) -> np.ndarray:
    """Project an entity of half-extent/radius ``radius`` out of arena bounds and active walls."""
    x, y = float(pos[0]), float(pos[1])
    lim = ARENA_BOUND - radius
    x = min(max(x, -lim), lim)
    y = min(max(y, -lim), lim)
    for _ in range(2):
        for i in range(walls.shape[0]):
            if walls[i, 4] < 0.5:
                continue
            cx, cy = float(walls[i, 0]), float(walls[i, 1])
            ehx = float(walls[i, 2]) + radius
            ehy = float(walls[i, 3]) + radius
            dx, dy = x - cx, y - cy
            px, py = ehx - abs(dx), ehy - abs(dy)
            if px > 0.0 and py > 0.0:
                if px < py:
                    x = cx + ehx if dx >= 0.0 else cx - ehx
                else:
                    y = cy + ehy if dy >= 0.0 else cy - ehy
        x = min(max(x, -lim), lim)
        y = min(max(y, -lim), lim)
    return np.array([x, y], dtype=np.float32)


def step_state(state: np.ndarray, action: np.ndarray, walls: np.ndarray) -> np.ndarray:
    """Advance unified 5D continuous state by one micro-step with solid square-crate pushing."""
    ax, ay, bx, by, bon = (float(state[i]) for i in range(5))
    act = clip_action_l2(action)
    delta = (MAX_STEP / float(SUBSTEPS)) * act
    agent = np.array([ax, ay], dtype=np.float32)
    box = np.array([bx, by], dtype=np.float32)
    eh = BOX_RADIUS + AGENT_RADIUS

    for _ in range(SUBSTEPS):
        agent = _resolve_aabb_collisions(agent + delta, walls, AGENT_RADIUS)
        if bon > 0.5:
            dx = float(agent[0] - box[0])
            dy = float(agent[1] - box[1])
            px = eh - abs(dx)
            py = eh - abs(dy)
            if px > 0.0 and py > 0.0:
                if px < py:
                    push_dir = np.array([-1.0 if dx >= 0.0 else 1.0, 0.0], dtype=np.float32)
                    overlap = px
                else:
                    push_dir = np.array([0.0, -1.0 if dy >= 0.0 else 1.0], dtype=np.float32)
                    overlap = py
                box = _resolve_aabb_collisions(box + push_dir * overlap, walls, BOX_RADIUS)
                dx2 = float(agent[0] - box[0])
                dy2 = float(agent[1] - box[1])
                px2 = eh - abs(dx2)
                py2 = eh - abs(dy2)
                if px2 > 0.0 and py2 > 0.0:
                    if px2 < py2:
                        agent[0] = box[0] + (eh if dx2 >= 0.0 else -eh)
                    else:
                        agent[1] = box[1] + (eh if dy2 >= 0.0 else -eh)
                    agent = _resolve_aabb_collisions(agent, walls, AGENT_RADIUS)
    return np.array([agent[0], agent[1], box[0], box[1], bon], dtype=np.float32)


# ---------------------------------------------------------------------------
# Fast System-1 Local Motor Controller ("Muscle Memory")
# ---------------------------------------------------------------------------


def run_sys1_macro(
    state: np.ndarray,
    subgoal: np.ndarray,
    walls: np.ndarray,
    *,
    max_micro: int = MACRO_MICRO_STEPS,
) -> tuple[np.ndarray, int]:
    """Execute one local 1-hop subgoal using fast low-level motor primitives (walk / push crate)."""
    cur = np.asarray(state, dtype=np.float32).copy()
    tgt = np.asarray(subgoal, dtype=np.float32)
    bon = float(cur[4]) > 0.5
    want_box_move = bon and tgt.shape[0] >= 4 and float(np.linalg.norm(tgt[2:4] - cur[2:4])) > 0.08
    used = 0
    for _ in range(max_micro):
        if want_box_move:
            b_err = tgt[2:4] - cur[2:4]
            b_dist = float(np.linalg.norm(b_err))
            if b_dist < 0.06:
                a_err = tgt[0:2] - cur[0:2]
                a_dist = float(np.linalg.norm(a_err))
                if a_dist < 0.08:
                    break
                act = a_err / max(a_dist, 1e-6) * min(1.0, a_dist / MAX_STEP)
            else:
                push_dir = b_err / b_dist
                behind_pt = cur[2:4] - push_dir * (AGENT_RADIUS + BOX_RADIUS + 0.02)
                to_behind = behind_pt - cur[0:2]
                rel = cur[0:2] - cur[2:4]
                along = float(np.dot(rel, -push_dir))
                lat = float(np.linalg.norm(rel - along * (-push_dir)))
                if along > 0.06 and lat < BOX_RADIUS * 0.85:
                    act = push_dir * min(1.0, (b_dist + 0.04) / MAX_STEP)
                else:
                    if float(np.dot(rel, push_dir)) > -0.02 and float(np.linalg.norm(rel)) < (BOX_RADIUS + 0.16):
                        perp = np.array([-push_dir[1], push_dir[0]], dtype=np.float32)
                        if float(np.dot(rel, perp)) < 0.0:
                            perp = -perp
                        act = 0.75 * perp - 0.55 * push_dir
                        act = act / max(float(np.linalg.norm(act)), 1e-6)
                    else:
                        d_b = float(np.linalg.norm(to_behind))
                        act = to_behind / max(d_b, 1e-6) * min(1.0, d_b / MAX_STEP)
        else:
            a_err = tgt[0:2] - cur[0:2]
            a_dist = float(np.linalg.norm(a_err))
            if a_dist < 0.06:
                break
            act = a_err / max(a_dist, 1e-6) * min(1.0, a_dist / MAX_STEP)
        cur = step_state(cur, act, walls)
        used += 1
    return cur, used


# ---------------------------------------------------------------------------
# Six Standard Continuous Planning Benchmarks
# ---------------------------------------------------------------------------


def _wall_segment_x(x: float, y0: float, y1: float, hx: float) -> list[float]:
    return [x, 0.5 * (y0 + y1), hx, 0.5 * (y1 - y0), 1.0]


def _wall_segment_y(y: float, x0: float, x1: float, hy: float) -> list[float]:
    return [0.5 * (x0 + x1), y, 0.5 * (x1 - x0), hy, 1.0]


def sample_open_goal(rng: np.random.Generator) -> PlanningEpisode:
    walls = np.zeros((MAX_WALLS, WALL_FEAT_DIM), dtype=np.float32)
    start_xy = rng.uniform(-0.80, 0.80, size=(2,)).astype(np.float32)
    for _ in range(32):
        goal_xy = rng.uniform(-0.80, 0.80, size=(2,)).astype(np.float32)
        if float(np.linalg.norm(goal_xy - start_xy)) >= 0.45:
            break
    start = np.array([start_xy[0], start_xy[1], 0.0, 0.0, 0.0], dtype=np.float32)
    return PlanningEpisode("OpenGoal", start, goal_xy, walls, np.zeros(2, dtype=np.float32))


def sample_two_rooms(rng: np.random.Generator) -> PlanningEpisode:
    wx = float(rng.uniform(-0.12, 0.12))
    hx = 0.075
    door_half = 0.21
    y_door = float(rng.uniform(-0.52, 0.52))
    walls = np.zeros((MAX_WALLS, WALL_FEAT_DIM), dtype=np.float32)
    walls[0] = _wall_segment_x(wx, -ARENA_BOUND, y_door - door_half, hx)
    walls[1] = _wall_segment_x(wx, y_door + door_half, ARENA_BOUND, hx)

    # Place start & goal on the same vertical side of the doorway so straight-line motion hits the wall
    side = -1.0 if y_door >= 0.0 else 1.0
    start_x = float(rng.uniform(-0.84, wx - 0.30))
    goal_x = float(rng.uniform(wx + 0.30, 0.84))
    start_y = float(np.clip(y_door + side * rng.uniform(0.32, 0.72), -0.84, 0.84))
    goal_y = float(np.clip(y_door + side * rng.uniform(0.32, 0.72), -0.84, 0.84))
    if rng.random() < 0.5:
        start_x, goal_x = goal_x, start_x
    start = np.array([start_x, start_y, 0.0, 0.0, 0.0], dtype=np.float32)
    goal_xy = np.array([goal_x, goal_y], dtype=np.float32)
    return PlanningEpisode("TwoRooms", start, goal_xy, walls, np.array([wx, y_door], dtype=np.float32))


def sample_four_rooms(rng: np.random.Generator) -> PlanningEpisode:
    """Classic continuous FourRooms maze with randomized cross offset and 4 randomized doorways."""
    wx = float(rng.uniform(-0.08, 0.08))
    wy = float(rng.uniform(-0.08, 0.08))
    thick = 0.055
    gap_half = 0.16

    y_south = float(rng.uniform(-0.66, -0.38))
    y_north = float(rng.uniform(0.38, 0.66))
    x_west = float(rng.uniform(-0.66, -0.38))
    x_east = float(rng.uniform(0.38, 0.66))

    walls = np.zeros((MAX_WALLS, WALL_FEAT_DIM), dtype=np.float32)
    # Vertical cross-wall split into 3 segments by y_south & y_north doorways
    walls[0] = _wall_segment_x(wx, -ARENA_BOUND, y_south - gap_half, thick)
    walls[1] = _wall_segment_x(wx, y_south + gap_half, y_north - gap_half, thick)
    walls[2] = _wall_segment_x(wx, y_north + gap_half, ARENA_BOUND, thick)
    # Horizontal cross-wall split into 3 segments by x_west & x_east doorways
    walls[3] = _wall_segment_y(wy, -ARENA_BOUND, x_west - gap_half, thick)
    walls[4] = _wall_segment_y(wy, x_west + gap_half, x_east - gap_half, thick)
    walls[5] = _wall_segment_y(wy, x_east + gap_half, ARENA_BOUND, thick)

    # Diagonal-opposite quadrants so agent must traverse 2 doorways!
    sx_sign = -1.0 if rng.random() < 0.5 else 1.0
    sy_sign = -1.0 if rng.random() < 0.5 else 1.0
    start_x = float(wx + sx_sign * rng.uniform(0.30, 0.72))
    start_y = float(wy + sy_sign * rng.uniform(0.30, 0.72))
    goal_x = float(wx - sx_sign * rng.uniform(0.30, 0.72))
    goal_y = float(wy - sy_sign * rng.uniform(0.30, 0.72))
    start = np.array([np.clip(start_x, -0.84, 0.84), np.clip(start_y, -0.84, 0.84), 0.0, 0.0, 0.0], dtype=np.float32)
    goal_xy = np.array([np.clip(goal_x, -0.84, 0.84), np.clip(goal_y, -0.84, 0.84)], dtype=np.float32)
    return PlanningEpisode("FourRooms", start, goal_xy, walls, np.array([wx, wy], dtype=np.float32))


def sample_slalom_baffle(rng: np.random.Generator) -> PlanningEpisode:
    """Staggered double-baffle S/Z-curve maze requiring alternating detours around opposing walls."""
    x1 = float(rng.uniform(-0.34, -0.22))
    x2 = float(rng.uniform(0.22, 0.34))
    hx = 0.065
    flip = 1.0 if rng.random() < 0.5 else -1.0
    # Wall 0 blocks from bottom up to y1_tip (or top down if flip == -1)
    y_open = float(rng.uniform(0.36, 0.48))
    walls = np.zeros((MAX_WALLS, WALL_FEAT_DIM), dtype=np.float32)
    if flip > 0.0:
        walls[0] = _wall_segment_x(x1, -ARENA_BOUND, y_open, hx)       # gap at top (+y)
        walls[1] = _wall_segment_x(x2, -y_open, ARENA_BOUND, hx)       # gap at bottom (-y)
        start_y = float(rng.uniform(-0.75, -0.10))
        goal_y = float(rng.uniform(0.10, 0.75))
    else:
        walls[0] = _wall_segment_x(x1, -y_open, ARENA_BOUND, hx)       # gap at bottom (-y)
        walls[1] = _wall_segment_x(x2, -ARENA_BOUND, y_open, hx)       # gap at top (+y)
        start_y = float(rng.uniform(0.10, 0.75))
        goal_y = float(rng.uniform(-0.75, -0.10))
    start_x = float(rng.uniform(-0.84, x1 - 0.24))
    goal_x = float(rng.uniform(x2 + 0.24, 0.84))
    start = np.array([start_x, start_y, 0.0, 0.0, 0.0], dtype=np.float32)
    goal_xy = np.array([goal_x, goal_y], dtype=np.float32)
    return PlanningEpisode("SlalomBaffle", start, goal_xy, walls, np.array([x1, flip * y_open], dtype=np.float32))


def sample_u_barrier(rng: np.random.Generator) -> PlanningEpisode:
    """Classic concave U-shaped bug-trap pocket requiring moving away from the goal first."""
    sign = 1.0 if rng.random() < 0.5 else -1.0
    back_x = sign * float(rng.uniform(0.06, 0.16))
    wing_half_y = float(rng.uniform(0.32, 0.42))
    wing_len = float(rng.uniform(0.46, 0.56))
    thick = 0.065

    walls = np.zeros((MAX_WALLS, WALL_FEAT_DIM), dtype=np.float32)
    # Back wall
    walls[0] = [back_x, 0.0, thick, wing_half_y + thick, 1.0]
    # Top and bottom wings extending toward -sign
    wing_cx = back_x - sign * (0.5 * wing_len)
    walls[1] = [wing_cx, +wing_half_y, 0.5 * wing_len, thick, 1.0]
    walls[2] = [wing_cx, -wing_half_y, 0.5 * wing_len, thick, 1.0]

    # Start deep inside the pocket; goal directly behind the back wall!
    start_x = back_x - sign * float(rng.uniform(0.18, 0.34))
    start_y = float(rng.uniform(-0.14, 0.14))
    goal_x = back_x + sign * float(rng.uniform(0.32, 0.55))
    goal_y = float(rng.uniform(-0.18, 0.18))
    start = np.array([np.clip(start_x, -0.84, 0.84), start_y, 0.0, 0.0, 0.0], dtype=np.float32)
    goal_xy = np.array([np.clip(goal_x, -0.84, 0.84), goal_y], dtype=np.float32)
    return PlanningEpisode("UBarrier", start, goal_xy, walls, np.array([back_x, 0.0], dtype=np.float32))


def sample_blocked_door(rng: np.random.Generator) -> PlanningEpisode:
    """4D relational task: solid square crate (width 0.36 > door opening 0.24) plugs the doorway."""
    wx = float(rng.uniform(-0.08, 0.08))
    hx = 0.075
    door_half = 0.12
    y_door = float(rng.uniform(-0.30, 0.30))

    walls = np.zeros((MAX_WALLS, WALL_FEAT_DIM), dtype=np.float32)
    walls[0] = _wall_segment_x(wx, -ARENA_BOUND, y_door - door_half, hx)
    walls[1] = _wall_segment_x(wx, y_door + door_half, ARENA_BOUND, hx)

    box_xy = np.array([wx - hx - BOX_RADIUS - 0.002, y_door], dtype=np.float32)
    start_x = float(rng.uniform(-0.82, wx - 0.50))
    goal_x = float(rng.uniform(wx + 0.36, 0.82))
    if rng.random() < 0.5:
        start_y = float(np.clip(y_door + rng.uniform(-0.08, 0.08), -0.78, 0.78))
        goal_y = float(np.clip(y_door + rng.uniform(-0.08, 0.08), -0.78, 0.78))
    else:
        side = 1.0 if y_door <= 0.0 else -1.0
        start_y = float(np.clip(y_door + side * rng.uniform(0.30, 0.55), -0.80, 0.80))
        goal_y = float(np.clip(y_door + side * rng.uniform(0.30, 0.55), -0.80, 0.80))
    start = np.array([start_x, start_y, box_xy[0], box_xy[1], 1.0], dtype=np.float32)
    goal_xy = np.array([goal_x, goal_y], dtype=np.float32)
    return PlanningEpisode("BlockedDoor", start, goal_xy, walls, np.array([wx, y_door], dtype=np.float32))


def sample_hidden_door_trap(rng: np.random.Generator) -> tuple[PlanningEpisode, np.ndarray]:
    """Partial-observability task: two doorways exist in ``walls_obs``, but the closer doorway is
    secretly sealed by an unmapped barrier in ``ep.walls`` (true physics).
    """
    wx = float(rng.uniform(-0.10, 0.10))
    hx = 0.075
    door_half = 0.19
    y_top = float(rng.uniform(0.38, 0.56))
    y_bot = float(rng.uniform(-0.56, -0.38))

    walls_obs = np.zeros((MAX_WALLS, WALL_FEAT_DIM), dtype=np.float32)
    walls_obs[0] = _wall_segment_x(wx, -ARENA_BOUND, y_bot - door_half, hx)
    walls_obs[1] = _wall_segment_x(wx, y_bot + door_half, y_top - door_half, hx)
    walls_obs[2] = _wall_segment_x(wx, y_top + door_half, ARENA_BOUND, hx)

    seal_top = rng.random() < 0.5
    walls_true = walls_obs.copy()
    if seal_top:
        walls_true[3] = _wall_segment_x(wx, y_top - door_half, y_top + door_half, hx)
        y_near = y_top
    else:
        walls_true[3] = _wall_segment_x(wx, y_bot - door_half, y_bot + door_half, hx)
        y_near = y_bot

    start_x = float(rng.uniform(-0.80, wx - 0.30))
    goal_x = float(rng.uniform(wx + 0.30, 0.80))
    start_y = float(np.clip(y_near + rng.uniform(-0.16, 0.16), -0.82, 0.82))
    goal_y = float(np.clip(y_near + rng.uniform(-0.16, 0.16), -0.82, 0.82))
    if rng.random() < 0.5:
        start_x, goal_x = goal_x, start_x
    start = np.array([start_x, start_y, 0.0, 0.0, 0.0], dtype=np.float32)
    goal_xy = np.array([goal_x, goal_y], dtype=np.float32)
    ep = PlanningEpisode("TwoRooms", start, goal_xy, walls_true, np.array([wx, y_near], dtype=np.float32))
    return ep, walls_obs


def sample_episode(task: PlanningTask, rng: np.random.Generator) -> PlanningEpisode:
    samplers = {
        "OpenGoal": sample_open_goal,
        "TwoRooms": sample_two_rooms,
        "FourRooms": sample_four_rooms,
        "SlalomBaffle": sample_slalom_baffle,
        "UBarrier": sample_u_barrier,
        "BlockedDoor": sample_blocked_door,
    }
    if task not in samplers:
        raise ValueError(f"Unknown planning task: {task!r}")
    return samplers[task](rng)


def sample_episodes(task: PlanningTask, count: int, seed: int) -> list[PlanningEpisode]:
    rng = np.random.default_rng(seed)
    return [sample_episode(task, rng) for _ in range(count)]


def sample_valid_agent_xy(
    rng: np.random.Generator, walls: np.ndarray, box_xy: np.ndarray | None = None
) -> np.ndarray:
    for _ in range(128):
        pt = rng.uniform(-0.88, 0.88, size=(2,)).astype(np.float32)
        if is_in_collision(pt, walls, margin=AGENT_RADIUS + 0.01):
            continue
        if box_xy is not None and max(abs(float(pt[0] - box_xy[0])), abs(float(pt[1] - box_xy[1]))) < (
            AGENT_RADIUS + BOX_RADIUS + 0.02
        ):
            continue
        return pt
    return np.array([-0.6, 0.0], dtype=np.float32)


def sample_valid_box_xy(rng: np.random.Generator, walls: np.ndarray) -> np.ndarray:
    for _ in range(128):
        pt = rng.uniform(-0.80, 0.80, size=(2,)).astype(np.float32)
        if not is_in_collision(pt, walls, margin=BOX_RADIUS + 0.01):
            return pt
    return np.array([-0.4, 0.0], dtype=np.float32)
