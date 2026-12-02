"""Obstacle field, landmark map and mission definition (deterministic, seed-fixed)."""
import numpy as np

VEHICLE_RADIUS = 0.30  # m, bounding sphere used for clearance/collision


class World:
    def __init__(self, seed=7):
        rng = np.random.default_rng(seed)
        self.start = np.array([0.0, 0.0])
        self.goal = np.array([46.0, 4.0])  # landing pad centre (xy)
        self.mission_xy = np.array([[0, 0], [24, 14], [44, -12], [62, 6], [46, 4]], float)
        self.cruise_alt = 2.5

        # hand-placed pillars that sit on the straight-line legs (force detours) ...
        forced = [(9, 4.5, 1.2), (14, 8.5, 1.0), (19, 10.5, 1.3), (30, 3, 1.2), (34, -3, 1.4),
                  (39, -4, 1.0), (47, -17, 1.3), (50, -6, 1.1), (54, -1, 1.2), (56, 2.5, 1.0),
                  (66, 11, 1.2), (58, 11, 1.0), (36, 12, 1.2), (28, -9, 1.2)]
        pillars = [(x, y, r, 9.0) for x, y, r in forced]
        # ... plus seeded random clutter
        tries = 0
        while len(pillars) < 30 and tries < 5000:
            tries += 1
            x, y, r = rng.uniform(4, 68), rng.uniform(-20, 20), rng.uniform(0.6, 1.4)
            if np.min(np.hypot(self.mission_xy[:, 0] - x, self.mission_xy[:, 1] - y)) < 4.5:
                continue
            if any(np.hypot(px - x, py - y) < pr + r + 2.5 for px, py, pr, _ in pillars):
                continue
            pillars.append((x, y, r, 9.0))
        self.pillars = np.array(pillars)
        # overhead slabs (planner must fly beneath): cx, cy, cz, hx, hy, hz
        self.slabs = np.array([[12.0, 6.5, 5.5, 3.0, 2.0, 1.5], [34.0, 1.0, 5.5, 3.0, 2.0, 1.5],
                               [52.0, -9.0, 5.5, 3.0, 2.0, 1.5]])

        # visual landmark map: points on pillar faces, scattered posts, pad fiducials
        L, N = [], []
        for x, y, r, h in self.pillars:
            for _ in range(3):
                a = rng.uniform(0, 2 * np.pi)
                n = np.array([np.cos(a), np.sin(a), 0.0])
                L.append([x + r * n[0], y + r * n[1], rng.uniform(0.4, 4.0)])
                N.append(n)
        for _ in range(24):
            L.append([rng.uniform(0, 70), rng.uniform(-22, 22), rng.uniform(0.0, 3.0)])
            N.append([0.0, 0.0, 0.0])
        for ang in np.linspace(0, 2 * np.pi, 8, endpoint=False):
            L.append([self.goal[0] + 3.5 * np.cos(ang), self.goal[1] + 3.5 * np.sin(ang), 0.0])
            N.append([0.0, 0.0, 0.0])
        self.landmarks = np.array(L)
        self.lm_normals = np.array(N)
        # the filter's *stored* map is imperfect (survey/SLAM error, persistent per landmark)
        self.map_sigma = 0.25
        self.landmarks_est = self.landmarks + rng.normal(0, self.map_sigma, self.landmarks.shape)

    def distance(self, P):
        """Signed distance (m) from points P (N,3) to the nearest obstacle surface (ground excluded)."""
        P = np.atleast_2d(P)
        d = np.full(len(P), np.inf)
        for cx, cy, r, h in self.pillars:
            dxy = np.hypot(P[:, 0] - cx, P[:, 1] - cy) - r
            dz = P[:, 2] - h
            dd = np.where(dz > 0, np.hypot(np.maximum(dxy, 0), dz), dxy)
            d = np.minimum(d, dd)
        for cx, cy, cz, hx, hy, hz in self.slabs:
            q = np.abs(P - np.array([cx, cy, cz])) - np.array([hx, hy, hz])
            dd = np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(axis=1), 0)
            d = np.minimum(d, dd)
        return d

    def clearance(self, P):
        """Clearance of the vehicle body (sphere) to obstacles; <0 means collision."""
        return self.distance(P) - VEHICLE_RADIUS
