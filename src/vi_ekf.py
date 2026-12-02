"""15-state error-state Visual-Inertial EKF + IMU-only strapdown dead-reckoning baseline.

Error state  dx = [dp(3) dv(3) dtheta(3) dbg(3) dba(3)],  R_true = R_hat (I + [dtheta]x)  (body-frame attitude error).
"""
import numpy as np
from quadrotor_dynamics import qmul, q2R, qexp, skew, GVEC
from vision_sensors import IMU, FLOW, RANGE, LM, GPS

I3 = np.eye(3)
I15 = np.eye(15)


def strapdown(p, v, q, bg, ba, gyro, acc, dt):
    """Shared nominal-state propagation (used by both the EKF and the IMU-only baseline)."""
    R = q2R(q)
    a = R @ (acc - ba) + GVEC
    p = p + v * dt + 0.5 * a * dt * dt
    v = v + a * dt
    q = qmul(q, qexp((gyro - bg) * dt))
    return p, v, q / np.sqrt(q @ q)


class IMUOnly:
    """Dead reckoning from the state handed over at GPS loss, with the bias estimates frozen at that instant."""

    def __init__(self, ekf):
        self.p, self.v, self.q = ekf.p.copy(), ekf.v.copy(), ekf.q.copy()
        self.bg, self.ba = ekf.bg.copy(), ekf.ba.copy()

    def propagate(self, gyro, acc, dt):
        self.p, self.v, self.q = strapdown(self.p, self.v, self.q, self.bg, self.ba, gyro, acc, dt)


class VIEKF:
    MAP_INFLATE = 3.0           # persistent map errors are correlated across frames -> inflate R (conservative)
    MAX_CONSEC_REJECT = 6
    GATE2, GATE1 = 16.0, 12.0   # chi-square gates (~99.97 % for 2 dof / 1 dof)

    def __init__(self, p, v, q, P0_sigmas, world):
        self.p, self.v, self.q = p.copy(), v.copy(), q.copy()
        self.bg, self.ba = np.zeros(3), np.zeros(3)
        self.P = np.diag(np.concatenate([[s] * 3 for s in P0_sigmas]) ** 2)
        self.world = world
        self.F = np.eye(15)
        # discrete process noise per second (slightly inflated, conservative tuning x1.3 in std)
        k = 1.3
        self.q_v = (k * IMU["acc_nd"]) ** 2
        self.q_th = (k * IMU["gyro_nd"]) ** 2
        self.q_bg = (k * IMU["gyro_rw"]) ** 2
        self.q_ba = (k * IMU["acc_rw"]) ** 2
        self.rejects = 0
        self.consec = {}

    # ------------------------------------------------------------------ propagation (200 Hz)
    def predict(self, gyro, acc, dt):
        w, f = gyro - self.bg, acc - self.ba
        R = q2R(self.q)
        F = self.F
        F[0:3, 3:6] = I3 * dt
        F[3:6, 6:9] = -R @ skew(f) * dt
        F[3:6, 12:15] = -R * dt
        F[6:9, 6:9] = I3 - skew(w) * dt
        F[6:9, 9:12] = -I3 * dt
        self.p, self.v, self.q = strapdown(self.p, self.v, self.q, self.bg, self.ba, gyro, acc, dt)
        P = F @ self.P @ F.T
        d = np.arange(15)
        P[d[3:6], d[3:6]] += self.q_v * dt
        P[d[6:9], d[6:9]] += self.q_th * dt
        P[d[9:12], d[9:12]] += self.q_bg * dt
        P[d[12:15], d[12:15]] += self.q_ba * dt
        self.P = 0.5 * (P + P.T)

    # ------------------------------------------------------------------ generic update
    def _update(self, r, H, Rm, gate=None, tag=None):
        P = self.P
        S = H @ P @ H.T + Rm
        Sinv = np.linalg.inv(S)
        if gate is not None and r @ Sinv @ r > gate:
            self.consec[tag] = self.consec.get(tag, 0) + 1
            self.rejects += 1
            if self.consec[tag] < self.MAX_CONSEC_REJECT:
                return False
        self.consec[tag] = 0     # accepted (or forced re-acquisition after a rejection streak: avoids gate lock-out)
        K = P @ H.T @ Sinv
        dx = K @ r
        A = I15 - K @ H
        P = A @ P @ A.T + K @ Rm @ K.T
        self.P = 0.5 * (P + P.T)
        self.p = self.p + dx[0:3]
        self.v = self.v + dx[3:6]
        q = qmul(self.q, qexp(dx[6:9]))
        self.q = q / np.sqrt(q @ q)
        self.bg = self.bg + dx[9:12]
        self.ba = self.ba + dx[12:15]
        return True

    # ------------------------------------------------------------------ sensor updates
    def update_gps(self, zp, zv):
        H = np.zeros((6, 15))
        H[0:3, 0:3] = I3
        H[3:6, 3:6] = I3
        Rm = np.diag(np.concatenate([GPS["sigma_p"] ** 2, [GPS["sigma_v"] ** 2] * 3]))
        self._update(np.concatenate([zp - self.p, zv - self.v]), H, Rm)

    def update_flow(self, v_meas, r_meas, light):
        """Optical-flow body-velocity (xy) measurement, already scaled by the laser range."""
        R = q2R(self.q)
        vb = R.T @ self.v
        H = np.zeros((2, 15))
        H[:, 3:6] = R.T[:2, :]
        H[:, 6:9] = skew(vb)[:2, :]
        sig = (FLOW["sigma_phi"] * light * r_meas) ** 2 + (FLOW["range_scale_sigma"] * vb[:2]) ** 2 + 0.01 ** 2
        self._update(v_meas - vb[:2], H, np.diag(sig * 1.3), self.GATE2, 'flow')

    def update_range(self, r_meas):
        R = q2R(self.q)
        r33 = R[2, 2]
        if r33 < 0.5 or self.p[2] < 0.02:
            return
        pred = self.p[2] / r33
        H = np.zeros((1, 15))
        H[0, 2] = 1.0 / r33
        H[0, 6] = self.p[2] * R[2, 1] / r33 ** 2
        H[0, 7] = -self.p[2] * R[2, 0] / r33 ** 2
        var = (RANGE["sigma0"] + RANGE["sigma_r"] * r_meas) ** 2 + (FLOW["range_scale_sigma"] * r_meas) ** 2
        self._update(np.array([r_meas - pred]), H, np.array([[var * 1.3]]), self.GATE1, 'range')

    def update_landmarks(self, obs, light):
        sig2 = (LM["sigma"] * light) ** 2 * 1.5
        for i, um in obs:
            R = q2R(self.q)
            d = self.world.landmarks_est[i] - self.p
            n = np.linalg.norm(d)
            if n < 1.0:
                continue
            uw = d / n
            ub = R.T @ uw
            e = np.array([0.0, 0.0, 1.0]) if abs(ub[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
            t1 = np.cross(ub, e)
            t1 /= np.linalg.norm(t1)
            T = np.vstack([t1, np.cross(ub, t1)])
            H3 = np.zeros((3, 15))
            H3[:, 0:3] = -R.T @ (I3 - np.outer(uw, uw)) / n
            H3[:, 6:9] = skew(ub)
            self._update(T @ (um - ub), T @ H3, (sig2 + (self.MAP_INFLATE * self.world.map_sigma / n) ** 2) * np.eye(2), self.GATE2, 'lm')

    # ------------------------------------------------------------------ accessors
    @property
    def sigmas(self):
        return np.sqrt(np.diag(self.P))
