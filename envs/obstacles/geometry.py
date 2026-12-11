"""Exact geometry predicates for obstacle-field validation.

Everything here is pure numpy on axis-aligned boxes (AABBs) — no physics engine,
no simulator — so a 10 000-seed audit of an obstacle generator runs in seconds.
That is the whole point: the invariants an obstacle field must satisfy are
*geometric*, so they should be checked geometrically and not inferred from
crashed episodes after a GPU has already been paid for.

An AABB is carried as a pair of (3,) arrays ``(lo, hi)``.

Why distances to the *surface* and not to centres: a 6 m wide pillar whose
centre is 5 m from a waypoint already contains that waypoint. Centre distances
are the standard way an obstacle invariant turns out to be a lie.
"""

from __future__ import annotations

import heapq

import numpy as np


# -- Point / segment vs AABB --------------------------------------------------

def point_aabb_distance(p: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    """Euclidean distance from point ``p`` to the AABB surface (0.0 if inside).

    Args:
        p: (3,) point.
        lo: (3,) box minimum corner.
        hi: (3,) box maximum corner.

    Returns:
        Distance in metres; exactly 0.0 when the point is inside or on the box.
    """
    p = np.asarray(p, dtype=float)
    d = np.maximum(np.maximum(lo - p, p - hi), 0.0)
    return float(np.linalg.norm(d))


def segment_aabb_distance(
    a: np.ndarray, b: np.ndarray, lo: np.ndarray, hi: np.ndarray, coarse: int = 64,
    refine: int = 20,
) -> float:
    """Distance from segment ``ab`` to the AABB surface (0.0 if it intersects).

    ``f(t) = point_aabb_distance(a + t (b - a))`` is convex in ``t`` (a norm of
    an affine map composed with the projection onto a convex set). So: evaluate
    a vectorised coarse scan, take the discrete minimiser — whose neighbours
    bracket the true minimum, by convexity — then ternary-search inside that
    bracket. Exact to ~1e-9 m and roughly an order of magnitude faster than
    ternary-searching the whole interval, which matters when an audit runs this
    millions of times.

    Args:
        a: (3,) segment start.
        b: (3,) segment end.
        lo: (3,) box minimum corner.
        hi: (3,) box maximum corner.
        coarse: samples in the vectorised scan.
        refine: ternary-search iterations inside the bracket.

    Returns:
        Minimum distance in metres over the segment.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    d = b - a

    ts = np.linspace(0.0, 1.0, coarse)
    pts = a[None, :] + ts[:, None] * d[None, :]
    gaps = np.maximum(np.maximum(lo[None, :] - pts, pts - hi[None, :]), 0.0)
    vals = np.sqrt((gaps * gaps).sum(axis=1))
    k = int(np.argmin(vals))
    if vals[k] == 0.0:
        return 0.0

    tlo = ts[max(k - 1, 0)]
    thi = ts[min(k + 1, coarse - 1)]

    def f(t: float) -> float:
        return point_aabb_distance(a + t * d, lo, hi)

    for _ in range(refine):
        m1 = tlo + (thi - tlo) / 3.0
        m2 = thi - (thi - tlo) / 3.0
        if f(m1) <= f(m2):
            thi = m2
        else:
            tlo = m1
    return min(f(tlo), f(thi), float(vals[k]))


def aabb_gap(lo_a, hi_a, lo_b, hi_b) -> float:
    """Separation between two AABBs: >0 apart, 0.0 touching or overlapping.

    Per-axis gaps combine Euclidean-ly, which is the true surface distance
    between two axis-aligned boxes.
    """
    lo_a, hi_a = np.asarray(lo_a, float), np.asarray(hi_a, float)
    lo_b, hi_b = np.asarray(lo_b, float), np.asarray(hi_b, float)
    gaps = np.maximum(np.maximum(lo_a - hi_b, lo_b - hi_a), 0.0)
    return float(np.linalg.norm(gaps))


def point_rect2d_distance(p_xy: np.ndarray, lo_xy: np.ndarray, hi_xy: np.ndarray) -> float:
    """2-D distance from a point to an axis-aligned rectangle (0.0 if inside)."""
    p_xy = np.asarray(p_xy, dtype=float)
    d = np.maximum(np.maximum(lo_xy - p_xy, p_xy - hi_xy), 0.0)
    return float(np.linalg.norm(d))


# -- 2-D free-space pathfinding (detour ratio / connectivity) -----------------

_SQRT2 = float(np.sqrt(2.0))


def grid_shortest_path(
    start_xy: np.ndarray,
    goal_xy: np.ndarray,
    rects: list[tuple[np.ndarray, np.ndarray]],
    inflate: float,
    resolution: float = 1.0,
    margin: float = 12.0,
    max_cells: int = 4_000_000,
) -> tuple[float | None, float, np.ndarray | None]:
    """Shortest obstacle-free 2-D path length from ``start_xy`` to ``goal_xy``.

    Obstacle footprints are inflated by ``inflate`` (the drone's own radius plus
    whatever safety margin the caller wants), so a path through the returned grid
    is one the airframe physically fits through. 8-connected A* with the
    Euclidean heuristic on a uniform grid.

    This is what makes "do the obstacles actually change the problem?" a number
    instead of an opinion: compare the returned length against the straight line.

    Args:
        start_xy: (2,) start point.
        goal_xy: (2,) goal point.
        rects: obstacle footprints as (lo_xy, hi_xy) pairs.
        inflate: metres to grow every footprint by.
        resolution: grid cell size in metres.
        margin: metres of padding around the start/goal bounding box.
        max_cells: refuse (and coarsen) rather than allocate more than this.

    Returns:
        ``(length, straight_line, path_xy)``. ``length`` is None when start,
        goal or the whole corridor is blocked — i.e. the field is infeasible.
        ``path_xy`` is (M, 2) grid-cell centres, or None.
    """
    start_xy = np.asarray(start_xy, dtype=float)[:2]
    goal_xy = np.asarray(goal_xy, dtype=float)[:2]
    lo = np.minimum(start_xy, goal_xy) - margin
    hi = np.maximum(start_xy, goal_xy) + margin
    # Make sure obstacles that bulge outside the direct corridor are represented.
    for r_lo, r_hi in rects:
        if np.all(r_hi[:2] > lo - inflate) and np.all(r_lo[:2] < hi + inflate):
            lo = np.minimum(lo, r_lo[:2] - inflate - resolution)
            hi = np.maximum(hi, r_hi[:2] + inflate + resolution)

    nx = int(np.ceil((hi[0] - lo[0]) / resolution)) + 1
    ny = int(np.ceil((hi[1] - lo[1]) / resolution)) + 1
    while nx * ny > max_cells:
        resolution *= 2.0
        nx = int(np.ceil((hi[0] - lo[0]) / resolution)) + 1
        ny = int(np.ceil((hi[1] - lo[1]) / resolution)) + 1

    xs = lo[0] + resolution * np.arange(nx)
    ys = lo[1] + resolution * np.arange(ny)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")

    blocked = np.zeros((nx, ny), dtype=bool)
    for r_lo, r_hi in rects:
        # A cell is blocked iff its centre is within `inflate` of the footprint:
        # distance to an axis-aligned rect, vectorised.
        dx = np.maximum(np.maximum(r_lo[0] - gx, gx - r_hi[0]), 0.0)
        dy = np.maximum(np.maximum(r_lo[1] - gy, gy - r_hi[1]), 0.0)
        blocked |= (dx * dx + dy * dy) <= inflate * inflate

    def to_cell(p: np.ndarray) -> tuple[int, int]:
        i = int(np.clip(round((p[0] - lo[0]) / resolution), 0, nx - 1))
        j = int(np.clip(round((p[1] - lo[1]) / resolution), 0, ny - 1))
        return i, j

    s = to_cell(start_xy)
    g = to_cell(goal_xy)

    # Octile distance on this very grid, obstacles ignored: the exact 8-connected
    # free-space reference for the snapped endpoints.
    adx = abs(xs[g[0]] - xs[s[0]])
    ady = abs(ys[g[1]] - ys[s[1]])
    free_length = float(abs(adx - ady) + _SQRT2 * min(adx, ady))

    if blocked[s] or blocked[g]:
        return None, free_length, None

    def h(i: int, j: int) -> float:
        return float(np.hypot(xs[i] - goal_xy[0], ys[j] - goal_xy[1]))

    dist = np.full((nx, ny), np.inf)
    prev = np.full((nx, ny, 2), -1, dtype=np.int32)
    dist[s] = 0.0
    pq: list[tuple[float, int, int]] = [(h(*s), s[0], s[1])]
    neigh = (
        (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
        (1, 1, _SQRT2), (1, -1, _SQRT2), (-1, 1, _SQRT2), (-1, -1, _SQRT2),
    )
    while pq:
        _, i, j = heapq.heappop(pq)
        if (i, j) == g:
            break
        d0 = dist[i, j]
        for di, dj, w in neigh:
            ni, nj = i + di, j + dj
            if ni < 0 or nj < 0 or ni >= nx or nj >= ny or blocked[ni, nj]:
                continue
            # Forbid diagonal corner-cutting between two blocked orthogonals.
            if di and dj and (blocked[i + di, j] and blocked[i, j + dj]):
                continue
            nd = d0 + w * resolution
            if nd < dist[ni, nj] - 1e-9:
                dist[ni, nj] = nd
                prev[ni, nj] = (i, j)
                heapq.heappush(pq, (nd + h(ni, nj), ni, nj))

    if not np.isfinite(dist[g]):
        return None, free_length, None

    path = []
    cur = g
    while cur != (-1, -1) and cur != s:
        path.append((xs[cur[0]], ys[cur[1]]))
        p = prev[cur[0], cur[1]]
        cur = (int(p[0]), int(p[1]))
        if cur == (-1, -1):
            break
    path.append((xs[s[0]], ys[s[1]]))
    path.reverse()
    return float(dist[g]), free_length, np.array(path, dtype=float)


def path_min_clearance(
    path_xy: np.ndarray, rects: list[tuple[np.ndarray, np.ndarray]]
) -> float:
    """Narrowest obstacle clearance encountered along a 2-D path, in metres."""
    if path_xy is None or len(path_xy) == 0 or not rects:
        return float("inf")
    worst = float("inf")
    for p in path_xy:
        for r_lo, r_hi in rects:
            worst = min(worst, point_rect2d_distance(p, r_lo[:2], r_hi[:2]))
    return worst


def grid_corridor_radius(
    start_xy: np.ndarray,
    goal_xy: np.ndarray,
    rects: list[tuple[np.ndarray, np.ndarray]],
    resolution: float = 1.0,
    margin: float = 25.0,
    cap: float = 25.0,
    max_cells: int = 4_000_000,
) -> float:
    """Half-width of the widest obstacle-free corridor from start to goal.

    Formally: the maximum over all paths of the minimum obstacle clearance along
    that path — a *bottleneck* (widest-path) problem, solved with a max-min
    Dijkstra over the per-cell clearance field.

    This is the fairness metric, and it is NOT the clearance along the shortest
    path. The shortest path hugs whatever inflation radius it was computed with,
    so its clearance is pinned to that radius and says nothing about whether the
    airframe has room. The widest corridor does: a drone of radius ``r`` can fly
    this field iff the returned value exceeds ``r`` plus whatever margin wind and
    control error demand.

    Args:
        start_xy: (2,) start point.
        goal_xy: (2,) goal point.
        rects: obstacle footprints as (lo_xy, hi_xy) pairs.
        resolution: grid cell size in metres.
        margin: padding around the start/goal bounding box.
        cap: clearance values are clipped here (an empty field is unbounded).
        max_cells: coarsen the grid rather than exceed this.

    Returns:
        Corridor half-width in metres; ``cap`` when there are no obstacles.
    """
    start_xy = np.asarray(start_xy, dtype=float)[:2]
    goal_xy = np.asarray(goal_xy, dtype=float)[:2]
    if not rects:
        return float(cap)

    lo = np.minimum(start_xy, goal_xy) - margin
    hi = np.maximum(start_xy, goal_xy) + margin
    for r_lo, r_hi in rects:
        if np.all(r_hi[:2] > lo - cap) and np.all(r_lo[:2] < hi + cap):
            lo = np.minimum(lo, r_lo[:2] - cap)
            hi = np.maximum(hi, r_hi[:2] + cap)

    nx = int(np.ceil((hi[0] - lo[0]) / resolution)) + 1
    ny = int(np.ceil((hi[1] - lo[1]) / resolution)) + 1
    while nx * ny > max_cells:
        resolution *= 2.0
        nx = int(np.ceil((hi[0] - lo[0]) / resolution)) + 1
        ny = int(np.ceil((hi[1] - lo[1]) / resolution)) + 1

    xs = lo[0] + resolution * np.arange(nx)
    ys = lo[1] + resolution * np.arange(ny)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")

    clear = np.full((nx, ny), float(cap))
    for r_lo, r_hi in rects:
        dx = np.maximum(np.maximum(r_lo[0] - gx, gx - r_hi[0]), 0.0)
        dy = np.maximum(np.maximum(r_lo[1] - gy, gy - r_hi[1]), 0.0)
        clear = np.minimum(clear, np.sqrt(dx * dx + dy * dy))

    def to_cell(p: np.ndarray) -> tuple[int, int]:
        i = int(np.clip(round((p[0] - lo[0]) / resolution), 0, nx - 1))
        j = int(np.clip(round((p[1] - lo[1]) / resolution), 0, ny - 1))
        return i, j

    s = to_cell(start_xy)
    g = to_cell(goal_xy)

    # Max-min Dijkstra: best[c] = widest bottleneck achievable from s to c.
    best = np.full((nx, ny), -1.0)
    best[s] = clear[s]
    pq: list[tuple[float, int, int]] = [(-best[s], s[0], s[1])]
    while pq:
        negb, i, j = heapq.heappop(pq)
        b = -negb
        if b < best[i, j] - 1e-12:
            continue
        if (i, j) == g:
            return float(b)
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            ni, nj = i + di, j + dj
            if ni < 0 or nj < 0 or ni >= nx or nj >= ny:
                continue
            nb = min(b, float(clear[ni, nj]))
            if nb > best[ni, nj] + 1e-12:
                best[ni, nj] = nb
                heapq.heappush(pq, (-nb, ni, nj))
    return float(max(best[g], 0.0))
