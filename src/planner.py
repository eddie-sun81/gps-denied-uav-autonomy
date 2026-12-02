"""3D occupancy-grid A* + obstacle inflation + cubic-spline trajectory with v/a bounds and clearance guarantee."""
import heapq
import time
import numpy as np
from scipy.interpolate import CubicSpline
from world import World, VEHICLE_RADIUS

DT = 0.005
T_TOTAL = 60.0
T_TAKEOFF = 5.0
T_LAND = 7.0
V_MAX = 5.0
A_MAX = 3.5
SAFETY_MARGIN = 0.8          # required min planned clearance (m) beyond the vehicle body
RES = 0.5
BOUNDS_LO = np.array([-4.0, -24.0, 0.5])
BOUNDS_HI = np.array([72.0, 24.0, 6.0])


class OccupancyGrid:
    def __init__(self, world, r_infl):
        self.res = RES
        self.lo = BOUNDS_LO
        self.shape = np.ceil((BOUNDS_HI - BOUNDS_LO) / RES).astype(int) + 1
        ii = np.indices(self.shape).reshape(3, -1).T
        centers = self.lo + ii * RES
        d = np.concatenate([world.distance(c) for c in np.array_split(centers, 8)])
        self.free = (d >= r_infl).reshape(self.shape)  # inflated-obstacle free space
        self.r_infl = r_infl

    def to_idx(self, p):
        return tuple(np.clip(np.round((np.asarray(p) - self.lo) / self.res).astype(int), 0, self.shape - 1))

    def to_xyz(self, idx):
        return self.lo + np.asarray(idx) * self.res


_NBRS = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) if (dx, dy, dz) != (0, 0, 0)]


def astar(grid, p_start, p_goal, cruise_alt=2.5, alt_weight=0.25):
    s, g = grid.to_idx(p_start), grid.to_idx(p_goal)
    free = grid.free
    if not free[s] or not free[g]:
        raise RuntimeError(f"A* start/goal inside inflated obstacle: {free[s]} {free[g]}")
    shp = grid.shape
    gx = np.array(g)
    gcost, parent, closed = {s: 0.0}, {}, set()
    h = lambda n: grid.res * float(np.linalg.norm(np.array(n) - gx))
    pq = [(h(s), 0.0, s)]
    while pq:
        _, gc, n = heapq.heappop(pq)
        if n in closed:
            continue
        closed.add(n)
        if n == g:
            break
        for dx, dy, dz in _NBRS:
            m = (n[0] + dx, n[1] + dy, n[2] + dz)
            if not (0 <= m[0] < shp[0] and 0 <= m[1] < shp[1] and 0 <= m[2] < shp[2]) or not free[m] or m in closed:
                continue
            step = grid.res * (dx * dx + dy * dy + dz * dz) ** 0.5
            z = grid.lo[2] + m[2] * grid.res
            c = gc + step * (1.0 + alt_weight * abs(z - cruise_alt))
            if c < gcost.get(m, 1e18):
                gcost[m] = c
                parent[m] = n
                heapq.heappush(pq, (c + h(m), c, m))
    else:
        raise RuntimeError("A*: no path")
    path, n = [g], g
    while n != s:
        n = parent[n]
        path.append(n)
    return np.array([grid.to_xyz(i) for i in path[::-1]])


def line_of_sight(world, a, b, r_infl, step=0.2):
    n = max(int(np.linalg.norm(b - a) / step), 2)
    P = a + (b - a) * np.linspace(0, 1, n)[:, None]
    return bool(np.all(world.distance(P) >= r_infl))


def shortcut(world, path, r_infl):
    out, i = [path[0]], 0
    while i < len(path) - 1:
        j = len(path) - 1
        while j > i + 1 and not line_of_sight(world, path[i], path[j], r_infl):
            j -= 1
        out.append(path[j])
        i = j
    return np.array(out)


def densify(pts, max_seg=5.0):
    out = [pts[0]]
    for a, b in zip(pts[:-1], pts[1:]):
        k = max(int(np.ceil(np.linalg.norm(b - a) / max_seg)), 1)
        for j in range(1, k + 1):
            out.append(a + (b - a) * j / k)
    return np.array(out)


def build_trajectory(waypoints3d):
    """Cubic spline through [pad, takeoff-top, ... cruise ..., land-top, pad]; chordal timing fitted to 60 s."""
    pts = np.vstack([[waypoints3d[0][0], waypoints3d[0][1], 0.0], waypoints3d, [waypoints3d[-1][0], waypoints3d[-1][1], 0.0]])
    seg = np.linalg.norm(np.diff(pts[1:-1], axis=0), axis=1)
    t_cruise = T_TOTAL - T_TAKEOFF - T_LAND
    times = np.concatenate([[0.0], T_TAKEOFF + np.concatenate([[0.0], np.cumsum(seg)]) / seg.sum() * t_cruise])
    times = np.concatenate([times, [T_TOTAL]])
    cs = CubicSpline(times, pts, bc_type="clamped")
    t = np.arange(0, T_TOTAL + DT / 2, DT)
    return cs, t, times, pts


def plan_mission(world=None, verbose=False):
    world = world or World()
    t0 = time.perf_counter()
    r_infl = VEHICLE_RADIUS + SAFETY_MARGIN
    attempts = []
    for _ in range(6):
        grid = OccupancyGrid(world, r_infl)
        legs = []
        for a, b in zip(world.mission_xy[:-1], world.mission_xy[1:]):
            pa, pb = np.r_[a, world.cruise_alt], np.r_[b, world.cruise_alt]
            raw = astar(grid, pa, pb, world.cruise_alt)
            raw[0], raw[-1] = pa, pb
            legs.append(shortcut(world, raw, r_infl))
        wps = np.vstack([legs[0]] + [lg[1:] for lg in legs[1:]])
        wps_d = densify(wps)
        cs, t, times, pts = build_trajectory(wps_d)
        pos, vel, acc = cs(t), cs(t, 1), cs(t, 2)
        spd, accn = np.linalg.norm(vel, axis=1).max(), np.linalg.norm(acc, axis=1).max()
        clr = world.clearance(pos).min()
        attempts.append((r_infl, clr, spd, accn))
        if verbose:
            print(f"plan attempt: r_infl={r_infl:.2f} min_clr={clr:.2f} vmax={spd:.2f} amax={accn:.2f}")
        if clr >= SAFETY_MARGIN and spd <= V_MAX and accn <= A_MAX:
            break
        r_infl += 0.25  # spline overshoot or bounds violated -> inflate and replan
    else:
        raise RuntimeError(f"planner failed to meet clearance/bounds: {attempts}")
    # yaw reference: follow heading of travel, low-pass filtered
    hs = np.hypot(vel[:, 0], vel[:, 1])
    raw = np.where(hs > 0.6, np.arctan2(vel[:, 1], vel[:, 0]), np.nan)
    first = np.argmax(~np.isnan(raw))
    raw[:first] = raw[first]
    for i in range(1, len(raw)):
        if np.isnan(raw[i]):
            raw[i] = raw[i - 1]
    raw = np.unwrap(raw)
    yaw = np.empty_like(raw)
    yaw[0], a = raw[0], DT / (1.0 + DT)
    for i in range(1, len(raw)):
        yaw[i] = yaw[i - 1] + a * (raw[i] - yaw[i - 1])
    horiz_len = float(np.sum(np.linalg.norm(np.diff(pos[:, :2], axis=0), axis=1)))
    return dict(t=t, pos=pos, vel=vel, acc=acc, yaw=yaw, waypoints=wps_d, knots=times,
                r_infl=r_infl, min_clearance=float(clr), v_max=float(spd), a_max=float(accn),
                path_length_m=horiz_len, plan_time_s=time.perf_counter() - t0,
                n_waypoints=int(len(wps_d)), replans=len(attempts) - 1)


class LocalSafetyMonitor:
    """10 Hz planner tick: checks the next `horizon` s of the reference against the obstacle map from the estimate."""

    def __init__(self, world, plan, horizon=1.5):
        self.world, self.plan, self.n = world, plan, int(horizon / 0.1)

    def tick(self, k, p_est):
        idx = np.minimum(k + 20 * np.arange(1, self.n + 1), len(self.plan["pos"]) - 1)
        ref = self.plan["pos"][idx]
        return float(self.world.clearance(np.vstack([p_est, ref])).min())
