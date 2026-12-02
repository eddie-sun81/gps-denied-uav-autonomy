import numpy as np
import pytest

import simulation as sim
from quadrotor_dynamics import Quadrotor, GeometricController, G, q2R
from simulation import SimConfig, run_flight, get_world_plan, T_GPS_LOSS, T_GPS_BACK


@pytest.fixture(scope="module")
def flight():
    return run_flight(SimConfig(seed=1, wind_peak=5.0, light=1.0, blackout_start=32.0))


def test_hover_equilibrium_trim():
    q = Quadrotor()
    y = q.hover_state(np.array([1.0, 2.0, 3.0]))
    f_trim = np.full(4, q.m * G / 4)
    # mixer returns equal motor thrusts for T = m g, zero moments
    assert np.allclose(q.mix(q.m * G, np.zeros(3)), f_trim)
    d = q.deriv(y, f_trim, np.zeros(3))
    assert np.linalg.norm(d) < 1e-9  # zero net force/torque -> zero state derivative
    # closed-loop hold with true state for 5 s: drift < 1 cm
    ctrl = GeometricController(q)
    fc = f_trim
    for _ in range(1000):
        y = q.step(y, fc, np.zeros(3), 0.005)
        fc, _ = ctrl.compute(y[0:3], y[3:6], y[6:10], y[10:13], (np.array([1.0, 2.0, 3.0]), np.zeros(3), np.zeros(3), 0.0), 0.005)
    assert np.linalg.norm(y[0:3] - [1, 2, 3]) < 0.01


def test_planned_trajectory_clearance_and_bounds():
    world, plan = get_world_plan()
    assert world.clearance(plan["pos"]).min() >= 0.8
    assert plan["v_max"] <= 5.0 and plan["a_max"] <= 3.5
    assert 100 < plan["path_length_m"] < 140
    assert np.linalg.norm(plan["pos"][-1][:2] - world.goal) < 1e-6 and abs(plan["pos"][-1][2]) < 1e-6


def test_ekf_covariance_symmetric_positive_definite(flight):
    assert flight["P_asym"].max() < 1e-12
    assert flight["P_min_eig"].min() > 0
    np.linalg.cholesky(flight["P_final"])  # raises if not PD
    assert np.all(flight["sig"] > 0) and np.all(np.isfinite(flight["sig"]))


def test_vi_ekf_drift_bounded_vs_imu_only(flight):
    m = flight["metrics"]
    t = flight["t"]
    den = (t >= T_GPS_LOSS) & (t < T_GPS_BACK)
    err = np.linalg.norm((flight["pe"] - flight["p"])[den, :2], axis=1)
    assert err.max() < 1.0                     # bounded through the 45 s denial
    assert m["rms_h_imu"] > 10 * m["rms_h_vi"]  # IMU-only runaway >= 10x worse
    # IMU-only error keeps growing: last-10 s mean >> first-10 s mean of the denial window
    e_imu = np.linalg.norm((flight["pimu"] - flight["p"])[den, :2], axis=1)
    assert e_imu[-2000:].mean() > 3 * e_imu[:2000].mean()
    assert m["passed"] and not m["collision"]


def test_covariance_recovers_after_camera_blackout(flight):
    t, s = flight["t"], flight["sig"][:, :3]
    pos_sig = np.sqrt((s ** 2).sum(1))
    b0, b1 = 32.0, 33.5
    pre = pos_sig[(t > b0 - 1) & (t < b0)].mean()
    peak = pos_sig[(t >= b0) & (t < b1 + 1.0)].max()
    post = pos_sig[(t > b1 + 3) & (t < b1 + 4)].mean()
    assert peak > 1.1 * pre        # covariance really inflates while blind
    assert post < 1.25 * pre       # and recovers within ~3 s of vision returning
    assert np.linalg.norm((flight["pe"] - flight["p"])[(t > b0) & (t < b1 + 3), :2], axis=1).max() < 0.5
