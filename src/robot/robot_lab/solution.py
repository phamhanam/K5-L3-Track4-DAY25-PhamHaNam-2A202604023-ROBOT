"""Your code for the Robot branch: fill in every ``# BEGIN TODO n`` ... ``# END TODO n`` block.

Units: metres, seconds, radians. Angles counter-clockwise, ``yaw = 0`` along +x.
Grids are indexed ``occ[i, j]`` with ``i`` along x and ``j`` along y (see ``world.GridSpec``).

TODO 1  fk_2link, ik_2link                 arm kinematics (2 revolute joints)
TODO 2  inflate_grid, scan_to_grid         occupancy grid from a LiDAR scan
TODO 3  astar                              grid planner, 8-connected
TODO 4  rrt_star                           sampling planner
TODO 5  shortcut, path_curvature           smoothing and the curvature it leaves
TODO 6  pure_pursuit                       steering law for a unicycle
TODO 7  navigate                           closed loop: follow a path until goal / contact / timeout
Bonus   navigate_replan                    plan on your own LiDAR map and replan while driving
"""
from __future__ import annotations

import heapq
import math

import numpy as np

from .world import (DT, ROBOT_RADIUS, V_MAX, W_MAX, GridSpec, grid_segment_free, lidar_scan, resample,
                    unicycle_step, wrap)

__all__ = ["fk_2link", "ik_2link", "inflate_grid", "scan_to_grid", "astar", "rrt_star", "shortcut",
           "path_curvature", "pure_pursuit", "navigate", "navigate_replan"]


# ============================================================================ TODO 1 · arm kinematics
def fk_2link(q, l1: float = 0.4, l2: float = 0.3) -> np.ndarray:
    """Forward kinematics of a planar arm with two revolute joints, base at the origin.

    Args:
        q: Joint angles ``(q1, q2)``; ``q2`` is measured relative to link 1.
        l1, l2: Link lengths (m).

    Returns:
        End-effector position ``array([x, y])``.
    """
    # BEGIN TODO 1
    q1, q2 = float(q[0]), float(q[1])
    x = l1 * math.cos(q1) + l2 * math.cos(q1 + q2)
    y = l1 * math.sin(q1) + l2 * math.sin(q1 + q2)
    return np.array([x, y], dtype=float)
    # END TODO 1


def ik_2link(x: float, y: float, l1: float = 0.4, l2: float = 0.3, elbow_up: bool = True):
    """Analytic inverse kinematics of the same arm.

    Returns:
        ``array([q1, q2])`` that reaches ``(x, y)``, or ``None`` if the point is out of reach.
        ``elbow_up=True`` picks the solution with ``q2 <= 0`` (elbow above the line base -> target for a target on +x).
        Both angles wrapped to ``[-pi, pi)``.
    """
    # BEGIN TODO 1
    r = math.hypot(x, y)
    eps = 1e-12
    if r < abs(l1 - l2) - eps or r > (l1 + l2) + eps:
        return None

    cos_q2 = (x * x + y * y - l1 * l1 - l2 * l2) / (2.0 * l1 * l2)
    cos_q2 = max(-1.0, min(1.0, cos_q2))
    theta = math.acos(cos_q2)

    q2 = -theta if elbow_up else theta
    q1 = math.atan2(y, x) - math.atan2(l2 * math.sin(q2), l1 + l2 * math.cos(q2))

    return np.array([float(wrap(q1)), float(wrap(q2))], dtype=float)
    # END TODO 1


# ============================================================================ TODO 2 · occupancy grid
def inflate_grid(occ, res: float, radius: float):
    """Grow every occupied cell by a disc of ``radius`` metres (a cell is occupied if its centre is within
    ``radius`` of an occupied cell centre). ``radius <= 0`` returns a copy."""
    # BEGIN TODO 2
    occ_bool = np.asarray(occ, dtype=bool)
    if radius <= 0.0 or not np.any(occ_bool):
        return occ_bool.copy()

    k = int(math.floor(radius / res + 1e-9))
    if k <= 0:
        return occ_bool.copy()

    nx, ny = occ_bool.shape
    padded = np.pad(occ_bool, k, mode="constant", constant_values=False)
    out = occ_bool.copy()
    r_sq = (radius + 1e-12) ** 2

    for di in range(-k, k + 1):
        for dj in range(-k, k + 1):
            if (di == 0 and dj == 0) or ((di * res) ** 2 + (dj * res) ** 2 > r_sq):
                continue
            out |= padded[k - di : k - di + nx, k - dj : k - dj + ny]

    return out
    # END TODO 2


def scan_to_grid(ranges, angles, pose, spec: GridSpec, max_range: float = 6.0, inflate: float = 0.0, occ=None):
    """Mark the end point of every beam that hit something (``range < max_range``) as occupied, then inflate.

    Args:
        ranges, angles: From ``world.lidar_scan`` (angles relative to the robot heading).
        pose: Robot pose ``(x, y, yaw)`` at the time of the scan.
        spec: Grid geometry; end points outside the grid are ignored.
        inflate: Inflation radius (m) applied with ``inflate_grid``.
        occ: Optional existing grid (hits before inflation) to add to; it is not modified.

    Returns:
        ``(hits, occ_inflated)``: the raw hit grid (use it as ``occ`` for the next scan) and the inflated grid.
    """
    # BEGIN TODO 2
    hits = np.zeros(spec.shape, dtype=bool) if occ is None else np.asarray(occ, dtype=bool).copy()

    ranges_arr = np.asarray(ranges, dtype=float)
    angles_arr = np.asarray(angles, dtype=float)
    hit_mask = ranges_arr < max_range

    if np.any(hit_mask):
        x, y, yaw = float(pose[0]), float(pose[1]), float(pose[2])
        theta = yaw + angles_arr[hit_mask]
        r_hit = ranges_arr[hit_mask]

        hx = x + r_hit * np.cos(theta)
        hy = y + r_hit * np.sin(theta)

        ii = np.floor((hx - spec.x0) / spec.res).astype(int)
        jj = np.floor((hy - spec.y0) / spec.res).astype(int)
        in_bounds = (ii >= 0) & (ii < spec.nx) & (jj >= 0) & (jj < spec.ny)

        hits[ii[in_bounds], jj[in_bounds]] = True

    occ_inflated = inflate_grid(hits, spec.res, inflate)
    return hits, occ_inflated
    # END TODO 2


# ============================================================================ TODO 3 · A*
def astar(occ, start, goal):
    """A* on an 8-connected grid.

    Moves cost 1 (straight) or sqrt(2) (diagonal); a diagonal move is allowed only if both side cells are free
    (no corner cutting). Use an admissible heuristic (octile or Euclidean distance).

    Args:
        occ: Bool grid, ``True`` = blocked.
        start, goal: Cells ``(i, j)``.

    Returns:
        ``(path, n_expanded)``: list of cells from start to goal inclusive (``None`` if no path or if start/goal
        is blocked or outside the grid) and the number of cells popped from the open list.
    """
    # BEGIN TODO 3
    grid = np.asarray(occ, dtype=bool)
    nx, ny = grid.shape
    si, sj = int(start[0]), int(start[1])
    gi, gj = int(goal[0]), int(goal[1])
    start_cell = (si, sj)
    goal_cell = (gi, gj)

    if not (0 <= si < nx and 0 <= sj < ny and 0 <= gi < nx and 0 <= gj < ny):
        return None, 0
    if grid[si, sj] or grid[gi, gj]:
        return None, 0

    sqrt2 = math.sqrt(2.0)
    sqrt2_m1 = sqrt2 - 1.0

    def heuristic(i: int, j: int) -> float:
        di = abs(i - gi)
        dj = abs(j - gj)
        return (di if di > dj else dj) + sqrt2_m1 * (dj if di > dj else di)

    neighbors = (
        (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
        (1, 1, sqrt2), (1, -1, sqrt2), (-1, 1, sqrt2), (-1, -1, sqrt2),
    )

    open_heap = [(heuristic(si, sj), 0.0, start_cell)]
    g_score = {start_cell: 0.0}
    parent = {}
    closed = set()
    n_expanded = 0

    while open_heap:
        _, neg_g, curr = heapq.heappop(open_heap)
        if curr in closed:
            continue
        closed.add(curr)
        n_expanded += 1

        if curr == goal_cell:
            path = [curr]
            while curr in parent:
                curr = parent[curr]
                path.append(curr)
            path.reverse()
            return path, n_expanded

        ci, cj = curr
        curr_g = -neg_g

        for di, dj, step_cost in neighbors:
            ni, nj = ci + di, cj + dj
            if not (0 <= ni < nx and 0 <= nj < ny):
                continue
            if grid[ni, nj]:
                continue
            if di != 0 and dj != 0:
                if grid[ci + di, cj] or grid[ci, cj + dj]:
                    continue

            nxt = (ni, nj)
            if nxt in closed:
                continue

            tentative_g = curr_g + step_cost
            if tentative_g < g_score.get(nxt, math.inf):
                g_score[nxt] = tentative_g
                parent[nxt] = curr
                f_score = tentative_g + heuristic(ni, nj)
                heapq.heappush(open_heap, (f_score, -tentative_g, nxt))

    return None, n_expanded
    # END TODO 3


# ============================================================================ TODO 4 · RRT*
def rrt_star(is_free, start, goal, bounds, rng, n_iter: int = 1500, step: float = 0.5, radius: float = 1.0,
             goal_bias: float = 0.1, goal_tol: float = 0.3):
    """RRT* in the plane.

    Each iteration: sample a point (the goal with probability ``goal_bias``, else uniform in ``bounds``), steer
    from the nearest node at most ``step`` m towards it, and if ``is_free(nearest, new)``:
    choose the parent among the nodes within ``radius`` that gives the lowest cost-to-come through a free segment,
    then rewire those neighbours through the new node when that lowers their cost.
    Keep iterating after the goal is first reached (that is what makes it RRT*, not RRT).

    Args:
        is_free: ``is_free(a, b) -> bool`` for the straight segment ``a -> b``.
        start, goal: ``(x, y)``.
        bounds: ``(xmin, ymin, xmax, ymax)``.
        rng: ``np.random.Generator`` (use only this for randomness).
        goal_tol: A node within this distance of the goal with a free segment to it can finish the path.

    Returns:
        ``(path, info)``: ``path`` is an ``(N, 2)`` array from start to exactly ``goal`` (``None`` if not found);
        ``info = {"n_nodes": int, "cost": float (path length, inf if none), "first_iter": int or None}``
        where ``first_iter`` is the iteration at which the goal was first reached.
    """
    # BEGIN TODO 4
    start_xy = np.asarray(start, dtype=float)[:2]
    goal_xy = np.asarray(goal, dtype=float)[:2]
    xmin, ymin, xmax, ymax = (float(v) for v in bounds)

    pts = np.empty((n_iter + 1, 2), dtype=float)
    pts[0] = start_xy
    parent = [-1] * (n_iter + 1)
    cost = np.zeros(n_iter + 1, dtype=float)
    children = [[] for _ in range(n_iter + 1)]
    n_nodes = 1

    goal_candidates = []
    first_iter = None

    d0 = float(np.linalg.norm(start_xy - goal_xy))
    if d0 <= goal_tol and is_free(start_xy, goal_xy):
        goal_candidates.append((0, d0))
        first_iter = 0

    for it in range(1, n_iter + 1):
        if rng.random() < goal_bias:
            q_rand = goal_xy
        else:
            q_rand = np.array([rng.uniform(xmin, xmax), rng.uniform(ymin, ymax)], dtype=float)

        dists = np.linalg.norm(pts[:n_nodes] - q_rand, axis=1)
        near_idx = int(np.argmin(dists))
        d_near = float(dists[near_idx])
        if d_near <= 1e-9:
            continue

        if d_near <= step:
            q_new = q_rand.copy()
        else:
            q_new = pts[near_idx] + (step / d_near) * (q_rand - pts[near_idx])

        if not is_free(pts[near_idx], q_new):
            continue

        d_new = np.linalg.norm(pts[:n_nodes] - q_new, axis=1)
        near_ids = np.flatnonzero(d_new <= radius)

        best_parent = near_idx
        best_cost = float(cost[near_idx] + d_new[near_idx])
        for j in near_ids:
            j = int(j)
            if j == near_idx:
                continue
            cand_cost = float(cost[j] + d_new[j])
            if cand_cost < best_cost and is_free(pts[j], q_new):
                best_parent = j
                best_cost = cand_cost

        new_idx = n_nodes
        pts[new_idx] = q_new
        parent[new_idx] = best_parent
        cost[new_idx] = best_cost
        children[best_parent].append(new_idx)
        n_nodes += 1

        for j in near_ids:
            j = int(j)
            if j == best_parent:
                continue
            new_j_cost = best_cost + float(d_new[j])
            if new_j_cost + 1e-12 < cost[j] and is_free(q_new, pts[j]):
                old_parent = parent[j]
                children[old_parent].remove(j)
                parent[j] = new_idx
                children[new_idx].append(j)
                delta = float(cost[j] - new_j_cost)
                stack = [j]
                while stack:
                    u = stack.pop()
                    cost[u] -= delta
                    stack.extend(children[u])

        d_goal = float(np.linalg.norm(q_new - goal_xy))
        if d_goal <= goal_tol and is_free(q_new, goal_xy):
            goal_candidates.append((new_idx, d_goal))
            if first_iter is None:
                first_iter = it

    if not goal_candidates:
        return None, {"n_nodes": n_nodes, "cost": math.inf, "first_iter": None}

    best_u, best_d_goal = min(goal_candidates, key=lambda item: float(cost[item[0]]) + item[1])
    chain = []
    cur = best_u
    while cur != -1:
        chain.append(pts[cur])
        cur = parent[cur]
    chain.reverse()

    if best_d_goal > 1e-9:
        chain.append(goal_xy.copy())
    else:
        chain[-1] = goal_xy.copy()

    path = np.vstack(chain)
    total_cost = float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1))) if len(path) > 1 else 0.0
    return path, {"n_nodes": n_nodes, "cost": total_cost, "first_iter": first_iter}
    # END TODO 4

# ============================================================================ TODO 5 · smoothing
def shortcut(path, is_free, rng, n_iter: int = 200):
    """Random shortcutting: pick two points on the path, and if the straight segment between them is free,
    replace everything in between by that segment. The first and last points never move.

    Returns:
        ``(N, 2)`` array, never longer than the input path.
    """
    # BEGIN TODO 5
    pts = np.asarray(path, dtype=float).copy()
    if len(pts) <= 2:
        return pts

    for _ in range(n_iter):
        n = len(pts)
        if n <= 2:
            break
        a, b = rng.integers(0, n, size=2)
        if a > b:
            a, b = b, a
        if b - a < 2:
            continue
        if is_free(pts[a], pts[b]):
            pts = np.vstack((pts[: a + 1], pts[b:]))

    return pts
    # END TODO 5


def path_curvature(path, spacing: float = 0.05) -> np.ndarray:
    """Curvature (1/m) along the path after ``world.resample(path, spacing)``.

    For three consecutive points ``a, b, c`` use the Menger curvature ``4 * area(a, b, c) / (|ab| |bc| |ca|)``
    with a sign: positive for a left turn. Returns an array with one value per interior point
    (empty if fewer than 3 points).
    """
    # BEGIN TODO 5
    p = np.asarray(path, dtype=float)
    if len(p) < 2:
        return np.empty((0,), dtype=float)

    pts = resample(p, spacing)
    if len(pts) < 3:
        return np.empty((0,), dtype=float)

    a = pts[:-2]
    b = pts[1:-1]
    c = pts[2:]

    u = b - a
    v = c - b
    w = c - a

    lab = np.linalg.norm(u, axis=1)
    lbc = np.linalg.norm(v, axis=1)
    lca = np.linalg.norm(w, axis=1)

    cross = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    denom = lab * lbc * lca
    valid = (lab > 1e-9) & (lbc > 1e-9) & (lca > 1e-9)

    kappa = np.zeros(len(b), dtype=float)
    kappa[valid] = 2.0 * cross[valid] / denom[valid]
    return kappa
    # END TODO 5

# ============================================================================ TODO 6 · pure pursuit
def pure_pursuit(pose, path, idx: int, lookahead: float, v_ref: float = 0.6, w_max: float = W_MAX):
    """Pure pursuit for a unicycle.

    1. Move ``idx`` forward (never backward) to the path point closest to the robot, searching only a short
       window ahead (at most ``2 * lookahead`` m of path) so a path that comes back near itself is not skipped.
    2. Target = first path point at least ``lookahead`` m from the robot, searching forward from ``idx``;
       if none is that far, the last point.
    3. ``alpha`` = bearing of the target in the robot frame. If ``|alpha| > pi/2`` turn in place:
       ``v = 0, w = w_max * sign(alpha)``. Otherwise ``w = 2 v_ref sin(alpha) / L`` with ``L`` the distance to the
       target; if ``|w| > w_max`` clip it and lower ``v`` so the turning radius stays the same.

    Args:
        pose: ``(x, y, yaw)``.
        path: ``(N, 2)`` points, densely spaced (use ``world.resample``).

    Returns:
        ``(v, w, idx, target)``.
    """
    # BEGIN TODO 6
    pts = np.asarray(path, dtype=float)
    x, y, yaw = float(pose[0]), float(pose[1]), float(pose[2])
    xy = np.array([x, y], dtype=float)

    n = len(pts)
    idx = max(0, min(int(idx), n - 1))

    if idx < n - 1 and lookahead > 0.0:
        seg_lens = np.linalg.norm(np.diff(pts[idx:], axis=0), axis=1)
        cum_s = np.cumsum(seg_lens)
        n_ahead = int(np.searchsorted(cum_s, 2.0 * lookahead, side="right"))
        window = pts[idx : idx + n_ahead + 1]
        idx = idx + int(np.argmin(np.linalg.norm(window - xy, axis=1)))

    d_fwd = np.linalg.norm(pts[idx:] - xy, axis=1)
    far = np.flatnonzero(d_fwd >= lookahead)
    if len(far) > 0:
        target_idx = idx + int(far[0])
    else:
        target_idx = n - 1

    target = pts[target_idx].copy()
    L = float(np.linalg.norm(target - xy))
    if L < 1e-9:
        return 0.0, 0.0, idx, target

    alpha = float(wrap(math.atan2(target[1] - y, target[0] - x) - yaw))

    if abs(alpha) > 0.5 * math.pi:
        v = 0.0
        w = float(w_max) if alpha > 0.0 else -float(w_max)
    else:
        v = float(v_ref)
        w = 2.0 * v * math.sin(alpha) / L
        if abs(w) > w_max:
            scale = float(w_max) / abs(w)
            v *= scale
            w = math.copysign(float(w_max), w)

    return float(v), float(w), int(idx), target
    # END TODO 6

# ============================================================================ TODO 7 · closed loop
def navigate(world, path, lookahead: float = 0.6, v_ref: float = 0.6, max_time: float = 60.0, goal_tol: float = 0.15,
             start_pose=None):
    """Follow ``path`` with ``pure_pursuit`` on the simulated robot until one of:

    * ``"goal"``: the robot centre is within ``goal_tol`` of the last path point,
    * ``"collision"``: ``world.collides(xy)`` after a step (stop there),
    * ``"timeout"``: ``max_time`` seconds elapsed.

    Steps: resample the path every 0.05 m; state ``[x, y, yaw, v, w]`` starts at ``start_pose`` (default
    ``world.start``) at rest; each step call ``pure_pursuit`` then ``unicycle_step`` from ``world.py`` (time step ``DT``).
    Within ``lookahead`` of the goal, scale ``v_ref`` by ``distance / lookahead`` (but at least 0.1 m/s) so the
    robot does not overshoot.

    Returns:
        ``{"status": str, "time": float, "traj": (T+1, 5) array of states including the start}``.
    """
    # BEGIN TODO 7
    pts = resample(path, 0.05)
    goal_xy = pts[-1].copy()

    pose0 = world.start if start_pose is None else start_pose
    state = np.array([float(pose0[0]), float(pose0[1]), float(wrap(pose0[2])), 0.0, 0.0], dtype=float)
    traj = [state.copy()]

    if float(np.linalg.norm(state[:2] - goal_xy)) <= goal_tol:
        return {"status": "goal", "time": 0.0, "traj": np.vstack(traj)}

    idx = 0
    n_steps = int(round(max_time / DT))

    for step in range(1, n_steps + 1):
        dist = float(np.linalg.norm(state[:2] - goal_xy))
        if lookahead > 0.0 and dist < lookahead:
            v_eff = min(float(v_ref), max(0.1, float(v_ref) * (dist / lookahead)))
        else:
            v_eff = float(v_ref)

        v_cmd, w_cmd, idx, _ = pure_pursuit(state[:3], pts, idx, lookahead, v_ref=v_eff)
        state = unicycle_step(state, v_cmd, w_cmd, DT)
        traj.append(state.copy())

        t_elapsed = step * DT
        if world.collides(state[:2]):
            return {"status": "collision", "time": t_elapsed, "traj": np.vstack(traj)}
        if float(np.linalg.norm(state[:2] - goal_xy)) <= goal_tol:
            return {"status": "goal", "time": t_elapsed, "traj": np.vstack(traj)}

    return {"status": "timeout", "time": n_steps * DT, "traj": np.vstack(traj)}
    # END TODO 7

# ============================================================================ Bonus · plan on your own map
def navigate_replan(world, lookahead: float = 0.6, v_ref: float = 0.6, res: float = 0.05,
                    inflate: float = ROBOT_RADIUS + 0.05, noise_std: float = 0.0, replan_every: float = 1.0,
                    max_time: float = 90.0, goal_tol: float = 0.15, seed: int = 0, n_beams: int = 180):
    """Drive from ``world.start`` to ``world.goal`` WITHOUT the prior map: the robot starts with an empty grid
    (unknown = free), scans with ``lidar_scan(world, pose, n_beams, noise_std=noise_std, rng=...)``, adds the hits
    with your ``scan_to_grid``, plans with your ``astar`` on the inflated grid and follows with ``pure_pursuit``.
    Every ``replan_every`` seconds it scans again and replans from where it is. If the robot's own cell or the goal
    cell becomes blocked in the inflated grid, clear a disc of ``inflate`` around it before planning.

    Returns:
        ``{"status": "goal"|"collision"|"timeout"|"no_path", "time", "traj", "n_replans", "map_hits": int}``.
    """
    # BEGIN BONUS
    x0, y0, x1, y1 = world.bounds
    spec = GridSpec(x0, y0, res, int(math.ceil((x1 - x0) / res)), int(math.ceil((y1 - y0) / res)))
    ii, jj = np.meshgrid(np.arange(spec.nx), np.arange(spec.ny), indexing="ij")
    cx = spec.x0 + (ii + 0.5) * spec.res
    cy = spec.y0 + (jj + 0.5) * spec.res

    hits = np.zeros(spec.shape, dtype=bool)
    rng = np.random.default_rng(seed)

    pose0 = world.start
    state = np.array([float(pose0[0]), float(pose0[1]), float(wrap(pose0[2])), 0.0, 0.0], dtype=float)
    goal_xy = np.asarray(world.goal, dtype=float)[:2]
    goal_cell = spec.to_cell(goal_xy)

    traj = [state.copy()]
    n_replans = 0
    r_sq = (inflate + 1e-12) ** 2

    def scan_and_plan():
        nonlocal hits, n_replans
        ranges, angles = lidar_scan(world, state[:3], n_beams, noise_std=noise_std, rng=rng)
        hits, occ_inf = scan_to_grid(ranges, angles, state[:3], spec, max_range=6.0, inflate=inflate, occ=hits)

        start_cell = spec.to_cell(state[:2])
        if spec.inside(start_cell) and occ_inf[start_cell]:
            occ_inf &= ((cx - state[0]) ** 2 + (cy - state[1]) ** 2) > r_sq
            occ_inf[start_cell] = False
        if spec.inside(goal_cell) and occ_inf[goal_cell]:
            occ_inf &= ((cx - goal_xy[0]) ** 2 + (cy - goal_xy[1]) ** 2) > r_sq
            occ_inf[goal_cell] = False

        n_replans += 1
        cell_path, _ = astar(occ_inf, start_cell, goal_cell)
        if cell_path is None:
            return None

        world_path = spec.to_xy(cell_path)
        if len(world_path) == 1:
            world_path = np.vstack((state[:2], goal_xy))
        else:
            world_path[0] = state[:2]
            world_path[-1] = goal_xy
        return resample(world_path, 0.05)

    if float(np.linalg.norm(state[:2] - goal_xy)) <= goal_tol:
        return {"status": "goal", "time": 0.0, "traj": np.vstack(traj), "n_replans": 0, "map_hits": 0}

    pts = scan_and_plan()
    if pts is None:
        return {"status": "no_path", "time": 0.0, "traj": np.vstack(traj),
                "n_replans": n_replans, "map_hits": int(hits.sum())}

    idx = 0
    n_steps = int(round(max_time / DT))
    replan_steps = max(1, int(round(replan_every / DT)))

    for step in range(1, n_steps + 1):
        dist = float(np.linalg.norm(state[:2] - goal_xy))
        if lookahead > 0.0 and dist < lookahead:
            v_eff = min(float(v_ref), max(0.1, float(v_ref) * (dist / lookahead)))
        else:
            v_eff = float(v_ref)

        v_cmd, w_cmd, idx, _ = pure_pursuit(state[:3], pts, idx, lookahead, v_ref=v_eff)
        state = unicycle_step(state, v_cmd, w_cmd, DT)
        traj.append(state.copy())

        t_elapsed = step * DT
        if world.collides(state[:2]):
            return {"status": "collision", "time": t_elapsed, "traj": np.vstack(traj),
                    "n_replans": n_replans, "map_hits": int(hits.sum())}
        if float(np.linalg.norm(state[:2] - goal_xy)) <= goal_tol:
            return {"status": "goal", "time": t_elapsed, "traj": np.vstack(traj),
                    "n_replans": n_replans, "map_hits": int(hits.sum())}

        if step % replan_steps == 0 and step < n_steps:
            new_pts = scan_and_plan()
            if new_pts is None:
                return {"status": "no_path", "time": t_elapsed, "traj": np.vstack(traj),
                        "n_replans": n_replans, "map_hits": int(hits.sum())}
            pts = new_pts
            idx = 0

    return {"status": "timeout", "time": n_steps * DT, "traj": np.vstack(traj),
            "n_replans": n_replans, "map_hits": int(hits.sum())}
    # END BONUS
    