"""Sensor simulators: 200 Hz IMU, 30 Hz downward optical flow + laser rangefinder, 10 Hz landmark bearings, GPS."""
import numpy as np
from quadrotor_dynamics import q2R

# --- nominal sensor parameters (shared with the EKF so its R/Q are consistent, not tuned per-run)
IMU = dict(gyro_nd=2.0e-4,        # rad/s/sqrt(Hz)
           gyro_rw=2.0e-5,        # rad/s^2/sqrt(Hz)  (bias random walk)
           gyro_b0=1.0e-3,        # rad/s  1-sigma turn-on bias
           acc_nd=3.0e-3,         # m/s^2/sqrt(Hz)
           acc_rw=3.0e-4,         # m/s^3/sqrt(Hz)
           acc_b0=0.04)           # m/s^2 1-sigma turn-on bias
FLOW = dict(sigma_phi=0.03,       # rad/s derotated flow noise (1x lighting)
            range_scale_sigma=0.01,  # per-flight laser scale error (1-sigma)
            min_range=0.4)
RANGE = dict(sigma0=0.02, sigma_r=0.005)
LM = dict(sigma=np.deg2rad(0.4), rmin=3.0, rmax=30.0, az=np.deg2rad(65), el=np.deg2rad(45), max_per_frame=5)
GPS = dict(sigma_p=np.array([0.6, 0.6, 1.0]), sigma_v=0.1)
RATE = dict(imu=200.0, flow=30.0, lm=10.0, gps=10.0)


class IMUSim:
    def __init__(self, rng, bias_scale=1.0):
        self.rng = rng
        self.bg = rng.normal(0, IMU["gyro_b0"] * bias_scale, 3)
        self.ba = rng.normal(0, IMU["acc_b0"] * bias_scale, 3)

    def sample(self, w_true, sf_true, dt):
        r = self.rng
        self.bg = self.bg + IMU["gyro_rw"] * np.sqrt(dt) * r.standard_normal(3)
        self.ba = self.ba + IMU["acc_rw"] * np.sqrt(dt) * r.standard_normal(3)
        gyro = w_true + self.bg + IMU["gyro_nd"] / np.sqrt(dt) * r.standard_normal(3)
        acc = sf_true + self.ba + IMU["acc_nd"] / np.sqrt(dt) * r.standard_normal(3)
        return gyro, acc


class FlowRangeSim:
    """Downward monocular optical flow (normalised image flow, rad/s) + laser range along the optical axis.

    Raw flow  phi = [-vbx/d + wy, -vby/d - wx]  (camera on body, optical axis = -z_b, d = range along axis).
    The sensor de-rotates with the *measured* gyro and multiplies by the *measured* range to give body velocity.
    """

    def __init__(self, rng, light=1.0):
        self.rng, self.light = rng, light
        self.scale_err = rng.normal(0, FLOW["range_scale_sigma"])  # laser scale error (persistent)

    def measure(self, p, v, q, w_true, gyro_meas, camera_ok):
        R = q2R(q)
        r33 = R[2, 2]
        if r33 < 0.5 or p[2] < 0.02:
            return None, None
        d = p[2] / r33
        rng = self.rng
        sr = RANGE["sigma0"] + RANGE["sigma_r"] * d
        r_meas = d * (1 + self.scale_err) + sr * rng.standard_normal()
        if not camera_ok or d < FLOW["min_range"]:
            return None, r_meas
        vb = R.T @ v
        phi = np.array([-vb[0] / d + w_true[1], -vb[1] / d - w_true[0]])
        phi += FLOW["sigma_phi"] * self.light * rng.standard_normal(2)
        phi_d = phi - np.array([gyro_meas[1], -gyro_meas[0]])
        return -phi_d * r_meas, r_meas


class LandmarkSim:
    def __init__(self, rng, world, light=1.0):
        self.rng, self.world, self.light = rng, world, light
        self.p_detect = max(0.4, 1.0 - 0.15 * (light - 1.0) / 1.5 * 1.5)

    def visible(self, p, q):
        R = q2R(q)
        d = self.world.landmarks - p
        rng_ = np.linalg.norm(d, axis=1)
        b = d @ R                              # rows = R^T d
        az = np.abs(np.arctan2(b[:, 1], b[:, 0]))
        el = np.abs(np.arctan2(b[:, 2], np.hypot(b[:, 0], b[:, 1])))
        facing = np.einsum("ij,ij->i", self.world.lm_normals, -d) > 0
        nrm0 = np.all(self.world.lm_normals == 0, axis=1)
        ok = (rng_ > LM["rmin"]) & (rng_ < LM["rmax"]) & (b[:, 0] > 0) & (az < LM["az"]) & (el < LM["el"]) & (facing | nrm0)
        return np.flatnonzero(ok)

    def measure(self, p, q, camera_ok):
        if not camera_ok:
            return []
        idx = self.visible(p, q)
        idx = idx[self.rng.random(len(idx)) < self.p_detect]
        if len(idx) > LM["max_per_frame"]:
            idx = self.rng.choice(idx, LM["max_per_frame"], replace=False)
        R = q2R(q)
        out = []
        for i in idx:
            u = R.T @ (self.world.landmarks[i] - p)
            u /= np.linalg.norm(u)
            e = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
            t1 = np.cross(u, e)
            t1 /= np.linalg.norm(t1)
            t2 = np.cross(u, t1)
            n = LM["sigma"] * self.light * self.rng.standard_normal(2)
            um = u + n[0] * t1 + n[1] * t2
            out.append((int(i), um / np.linalg.norm(um)))
        return out


class GPSSim:
    def __init__(self, rng):
        self.rng = rng

    def measure(self, p, v):
        return p + GPS["sigma_p"] * self.rng.standard_normal(3), v + GPS["sigma_v"] * self.rng.standard_normal(3)
