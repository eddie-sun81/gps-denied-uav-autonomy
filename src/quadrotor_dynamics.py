"""6-DOF quadrotor (quaternion attitude), motor mixing/saturation/lag, drag, wind, geometric controller."""
import numpy as np

G = 9.80665
GVEC = np.array([0.0, 0.0, -G])


# ---------------------------------------------------------------- quaternion / SO(3) helpers (q = [w,x,y,z], body->world)
def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def q2R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def qexp(v):
    """Quaternion for rotation vector v."""
    a = np.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if a < 1e-9:
        q = np.array([1.0, 0.5 * v[0], 0.5 * v[1], 0.5 * v[2]])
        return q / np.sqrt(q @ q)
    s = np.sin(0.5 * a) / a
    return np.array([np.cos(0.5 * a), s * v[0], s * v[1], s * v[2]])


def skew(v):
    return np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])


def vee(S):
    return np.array([S[2, 1], S[0, 2], S[1, 0]])


def yaw_quat(psi):
    return np.array([np.cos(psi / 2), 0.0, 0.0, np.sin(psi / 2)])


def R2q(R):
    t = np.trace(R)
    if t > 0:
        s = 0.5 / np.sqrt(t + 1)
        q = np.array([0.25 / s, (R[2, 1] - R[1, 2]) * s, (R[0, 2] - R[2, 0]) * s, (R[1, 0] - R[0, 1]) * s])
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2 * np.sqrt(1 + R[i, i] - R[j, j] - R[k, k])
        q = np.zeros(4)
        q[0] = (R[k, j] - R[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (R[j, i] + R[i, j]) / s
        q[1 + k] = (R[k, i] + R[i, k]) / s
    return q / np.linalg.norm(q)


# ---------------------------------------------------------------- plant
class Quadrotor:
    """1.2 kg X-frame quadrotor. State y = [p(3) v(3) q(4) w(3) f(4)] (f = actual motor thrusts, N)."""

    def __init__(self):
        self.m = 1.2
        self.J = np.diag([0.011, 0.011, 0.021])
        self.Jinv = np.linalg.inv(self.J)
        self.arm = 0.17
        self.k_m = 0.016        # yaw torque / thrust (m)
        self.f_max = 6.0        # N per motor  (thrust/weight ~2.0)
        self.tau = 0.03         # motor lag (s)
        self.c_drag = 0.15      # linear drag (N s/m)
        d = self.arm / np.sqrt(2)
        # [T, Mx, My, Mz] = A f ; motors: 1 (+x,-y) 2 (+x,+y) 3 (-x,+y) 4 (-x,-y)
        self.A = np.array([[1, 1, 1, 1], [-d, d, d, -d], [-d, -d, d, d],
                           [-self.k_m, self.k_m, -self.k_m, self.k_m]])
        self.Ainv = np.linalg.inv(self.A)

    def hover_state(self, p, psi=0.0):
        y = np.zeros(17)
        y[0:3], y[6:10] = p, yaw_quat(psi)
        y[13:17] = self.m * G / 4
        return y

    def mix(self, T, M):
        """Wrench -> saturated motor thrust commands."""
        f = self.Ainv @ np.array([T, M[0], M[1], M[2]])
        return np.clip(f, 0.0, self.f_max)

    def drag_world(self, v, wind):
        return -self.c_drag * (v - wind)

    def deriv(self, y, fcmd, wind):
        v, q, w, f = y[3:6], y[6:10], y[10:13], y[13:17]
        R = q2R(q)
        T = f.sum()
        acc = (R[:, 2] * T + self.drag_world(v, wind)) / self.m + GVEC
        M = self.A[1:] @ f
        Jw = self.J @ w
        wdot = self.Jinv @ (M - np.array([w[1] * Jw[2] - w[2] * Jw[1], w[2] * Jw[0] - w[0] * Jw[2],
                                           w[0] * Jw[1] - w[1] * Jw[0]]))
        qdot = 0.5 * qmul(q, np.array([0.0, w[0], w[1], w[2]]))
        return np.concatenate([v, acc, qdot, wdot, (fcmd - f) / self.tau])

    def step(self, y, fcmd, wind, dt):
        k1 = self.deriv(y, fcmd, wind)
        k2 = self.deriv(y + 0.5 * dt * k1, fcmd, wind)
        k3 = self.deriv(y + 0.5 * dt * k2, fcmd, wind)
        k4 = self.deriv(y + dt * k3, fcmd, wind)
        yn = y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        yn[6:10] /= np.linalg.norm(yn[6:10])
        if yn[2] <= 0.0:  # ground contact: rigid ground with static friction while thrust < weight
            yn[2] = 0.0
            yn[5] = max(yn[5], 0.0)
            if self.grounded(yn, wind):
                yn[3:6] = 0.0
        return yn

    def grounded(self, y, wind):
        """On the ground and net vertical (thrust+drag) force does not lift the vehicle off."""
        if y[2] > 1e-9:
            return False
        R = q2R(y[6:10])
        fz = (R[:, 2] * y[13:17].sum() + self.drag_world(y[3:6], wind))[2]
        return fz <= self.m * G

    def specific_force_body(self, y, wind):
        """What an ideal accelerometer measures: (thrust + drag)/m in the body frame."""
        R = q2R(y[6:10])
        if self.grounded(y, wind):      # contact force cancels everything: accelerometer reads +g along world z
            return R.T @ np.array([0.0, 0.0, G])
        return np.array([0.0, 0.0, y[13:17].sum()]) / self.m + R.T @ self.drag_world(y[3:6], wind) / self.m


# ---------------------------------------------------------------- wind
def make_wind(n, dt, peak, rng):
    """Time-varying wind: slowly swinging mean (2..peak m/s) + OU turbulence, magnitude gusting up to ~peak."""
    t = np.arange(n) * dt
    ang = rng.uniform(0, 2 * np.pi)
    u = np.array([np.cos(ang), np.sin(ang), 0.0])
    lo = min(2.0, peak)
    mag = lo + (peak - lo) * (0.5 + 0.5 * np.sin(2 * np.pi * t / rng.uniform(14, 22) + rng.uniform(0, 6.28)))
    # sharp 1-cos gusts on top
    for tg in rng.uniform(5, 55, 3):
        w = (t > tg) & (t < tg + 3.0)
        mag = mag + 0.25 * (peak - lo) * w * 0.5 * (1 - np.cos(2 * np.pi * (t - tg) / 3.0))
    mag = np.minimum(mag, peak)
    ou = np.zeros((n, 3))
    a, s = np.exp(-dt / 2.0), 0.12 * peak * np.sqrt(1 - np.exp(-2 * dt / 2.0))
    nz = rng.standard_normal((n, 3)) * s
    nz[:, 2] *= 0.3
    for i in range(1, n):
        ou[i] = a * ou[i - 1] + nz[i]
    return mag[:, None] * u[None, :] + ou


# ---------------------------------------------------------------- controller
class GeometricController:
    """Cascaded position -> velocity -> attitude (geometric SO(3)) controller acting on *estimated* state."""

    def __init__(self, quad):
        self.q = quad
        self.kp = np.array([3.0, 3.0, 5.0])
        self.kd = np.array([3.4, 3.4, 4.2])
        self.ki = np.array([0.6, 0.6, 1.0])
        self.kR = np.array([1.6, 1.6, 0.8])
        self.kW = np.array([0.24, 0.24, 0.23])
        self.int = np.zeros(3)
        self.max_tilt = np.deg2rad(35)

    def reset(self):
        self.int[:] = 0

    def compute(self, p, v, q, w, ref, dt):
        pd, vd, ad, psi = ref
        ep, ev = p - pd, v - vd
        self.int = np.clip(self.int + ep * dt, -2.0, 2.0)
        acmd = ad - self.kp * ep - self.kd * ev - self.ki * self.int
        F = self.q.m * (acmd - GVEC)
        # tilt limit
        horiz = np.hypot(F[0], F[1])
        Fz = max(F[2], 0.3 * self.q.m * G)
        lim = Fz * np.tan(self.max_tilt)
        if horiz > lim:
            F[0:2] *= lim / horiz
        F[2] = Fz
        R = q2R(q)
        T = float(F @ R[:, 2])
        b3 = F / np.linalg.norm(F)
        c = np.array([np.cos(psi), np.sin(psi), 0.0])
        b2 = np.cross(b3, c)
        b2 /= np.linalg.norm(b2)
        b1 = np.cross(b2, b3)
        Rd = np.column_stack([b1, b2, b3])
        eR = 0.5 * vee(Rd.T @ R - R.T @ Rd)
        M = -self.kR * eR - self.kW * w + np.cross(w, self.q.J @ w)
        return self.q.mix(max(T, 0.0), M), T
