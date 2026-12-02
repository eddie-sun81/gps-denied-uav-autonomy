"""Closed-loop 60 s mission: truth plant + sensors + VI-EKF (in the control loop) + IMU-only baseline."""
import sys
import time
from dataclasses import dataclass, asdict
import numpy as np

from world import World
from planner import plan_mission, LocalSafetyMonitor, DT, T_TOTAL
from quadrotor_dynamics import Quadrotor, GeometricController, make_wind, yaw_quat, q2R, G
from vision_sensors import IMUSim, FlowRangeSim, LandmarkSim, GPSSim, RATE, IMU
from vi_ekf import VIEKF, IMUOnly

T_GPS_LOSS, T_GPS_BACK = 10.0, 55.0


@dataclass
class SimConfig:
    seed: int = 1
    wind_peak: float = 5.0         # m/s
    light: float = 1.0             # noise inflation factor (1x..2.5x)
    blackout_start: float = 32.0   # s
    blackout_dur: float = 1.5      # s
    bias_scale: float = 1.0        # multiplier on IMU turn-on bias sigma
    gps_restore: bool = True       # GPS returns at t=55 s
    timing: bool = False


_WORLD, _PLAN = None, None


def get_world_plan():
    global _WORLD, _PLAN
    if _PLAN is None:
        _WORLD = World()
        _PLAN = plan_mission(_WORLD)
    return _WORLD, _PLAN


def run_flight(cfg: SimConfig):
    world, plan = get_world_plan()
    rng = np.random.default_rng(cfg.seed)
    N = int(round(T_TOTAL / DT))
    quad = Quadrotor()
    ctrl = GeometricController(quad)
    wind = make_wind(N + 2, DT, cfg.wind_peak, rng)
    imu = IMUSim(rng, cfg.bias_scale)
    flow = FlowRangeSim(rng, cfg.light)
    lms = LandmarkSim(rng, world, cfg.light)
    gps = GPSSim(rng)
    monitor = LocalSafetyMonitor(world, plan)
    b0, b1 = cfg.blackout_start, cfg.blackout_start + cfg.blackout_dur

    y = quad.hover_state(plan["pos"][0], plan["yaw"][0])
    q0_err = np.array([1.0, *(rng.normal(0, 0.003, 3) / 2)])
    from quadrotor_dynamics import qmul
    ekf = VIEKF(y[0:3] + rng.normal(0, [0.3, 0.3, 0.05]), np.zeros(3), qmul(y[6:10], q0_err / np.linalg.norm(q0_err)),
                [0.5, 0.1, 0.02, 1.5 * IMU["gyro_b0"], 1.5 * IMU["acc_b0"]], world)
    # P0 sigma list is per 3-block (p, v, theta, bg, ba)
    dr = None
    fcmd = np.full(4, quad.m * G / 4)
    sf_prev = quad.specific_force_body(y, wind[0])

    keys = ["p", "v", "q", "pe", "ve", "qe", "sp", "sv", "st", "bge", "bae", "bgt", "bat", "pi", "n_lm", "ready"]
    L = {k: [] for k in ["p", "v", "q", "pe", "ve", "qe", "sig", "bg_est", "ba_est", "bg_true", "ba_true", "pimu", "wind"]}
    n_lm_log, lm_clear, eig_log, asym_log = [], [], [], []
    tm = {k: [] for k in ["imu_prop", "flow_range", "landmark", "planner", "control", "sim_step"]}
    pc = time.perf_counter
    next_flow, next_lm, next_gps, nflow, nlm = 0.0, 0.0, 0.0, 0, 0
    planner_clear = np.inf
    mon_min = []

    for k in range(N):
        t = k * DT
        tn = t + DT
        t0 = pc()
        y = quad.step(y, fcmd, wind[k], DT)
        sf_new = quad.specific_force_body(y, wind[k + 1])
        gyro, acc = imu.sample(y[10:13], 0.5 * (sf_prev + sf_new), DT)
        sf_prev = sf_new
        t1 = pc()
        ekf.predict(gyro, acc, DT)
        if tn >= T_GPS_LOSS:
            if dr is None:
                dr = IMUOnly(ekf)
            else:
                dr.propagate(gyro, acc, DT)
        t2 = pc()
        in_blackout = b0 <= tn < b1
        gps_on = tn < T_GPS_LOSS or (cfg.gps_restore and tn >= T_GPS_BACK)
        if gps_on and tn >= next_gps:
            zp, zv = gps.measure(y[0:3], y[3:6])
            ekf.update_gps(zp, zv)
            next_gps += 1 / RATE["gps"]
        tf0 = pc()
        if tn >= next_flow:
            v_meas, r_meas = flow.measure(y[0:3], y[3:6], y[6:10], y[10:13], gyro, not in_blackout)
            tf1 = pc()
            if r_meas is not None:
                ekf.update_range(r_meas)
                if v_meas is not None:
                    ekf.update_flow(v_meas, r_meas, cfg.light)
            next_flow += 1 / RATE["flow"]
            tm["flow_range"].append(pc() - tf1)
        tl0 = pc()
        if tn >= next_lm:
            obs = lms.measure(y[0:3], y[6:10], not in_blackout)
            tl1 = pc()
            ekf.update_landmarks(obs, cfg.light)
            n_lm_log.append((tn, len(obs)))
            next_lm += 1 / RATE["lm"]
            tm["landmark"].append(pc() - tl1)
        t3 = pc()
        if k % 20 == 0:
            planner_clear = monitor.tick(k, ekf.p)
            mon_min.append(planner_clear)
            tm["planner"].append(pc() - t3)
        t3 = pc()
        t4 = pc()
        kk = min(k + 1, len(plan["pos"]) - 1)
        ref = (plan["pos"][kk], plan["vel"][kk], plan["acc"][kk], plan["yaw"][kk])
        fcmd, _ = ctrl.compute(ekf.p, ekf.v, ekf.q, gyro - ekf.bg, ref, DT)
        t5 = pc()
        if cfg.timing:
            tm["imu_prop"].append(t2 - t1)
            tm["control"].append(t5 - t4)
            tm["sim_step"].append(t1 - t0)

        L["p"].append(y[0:3]); L["v"].append(y[3:6]); L["q"].append(y[6:10])
        L["pe"].append(ekf.p); L["ve"].append(ekf.v); L["qe"].append(ekf.q)
        L["sig"].append(ekf.sigmas[:9].copy())
        L["bg_est"].append(ekf.bg); L["ba_est"].append(ekf.ba)
        L["bg_true"].append(imu.bg); L["ba_true"].append(imu.ba)
        L["pimu"].append(dr.p.copy() if dr is not None else ekf.p.copy())
        L["wind"].append(wind[k])
        if k % 200 == 0:
            eig_log.append(np.linalg.eigvalsh(ekf.P).min())
            asym_log.append(np.abs(ekf.P - ekf.P.T).max())

    out = {k: np.array(v) for k, v in L.items()}
    out["t"] = (np.arange(N) + 1) * DT
    out["cfg"] = asdict(cfg)
    out["n_lm"] = np.array(n_lm_log)
    out["P_min_eig"], out["P_asym"] = np.array(eig_log), np.array(asym_log)
    out["timing"] = {k: np.array(v) for k, v in tm.items()}
    out["ekf_rejects"] = ekf.rejects
    out["P_final"] = ekf.P
    out["monitor_min_clearance"] = float(np.min(mon_min))
    out["metrics"] = compute_metrics(out, world, plan, cfg)
    return out


def compute_metrics(o, world, plan, cfg):
    t = o["t"]
    err_vi = np.linalg.norm((o["pe"] - o["p"])[:, :2], axis=1)
    err_imu = np.linalg.norm((o["pimu"] - o["p"])[:, :2], axis=1)
    den = (t >= T_GPS_LOSS) & (t < T_GPS_BACK)
    clr = world.clearance(o["p"][np.arange(len(t)) > 0 if False else slice(None)])
    airborne = o["p"][:, 2] > 0.3
    min_clr = float(clr[airborne].min()) if airborne.any() else float("nan")
    land = np.linalg.norm(o["p"][-1, :2] - world.goal)
    i55 = int(np.searchsorted(t, T_GPS_BACK)) - 1
    return dict(
        rms_h_vi=float(np.sqrt(np.mean(err_vi[den] ** 2))),
        rms_h_imu=float(np.sqrt(np.mean(err_imu[den] ** 2))),
        max_h_vi=float(err_vi[den].max()), max_h_imu=float(err_imu[den].max()),
        err_vi_at_gps_return=float(err_vi[i55]), err_imu_at_gps_return=float(err_imu[i55]),
        landing_err=float(land),
        landing_err_est=float(np.linalg.norm(o["pe"][-1, :2] - o["p"][-1, :2])),
        min_clearance=min_clr, collision=bool(min_clr < 0.0),
        passed=bool(land < 1.5 and min_clr >= 0.0),
        final_xy=[float(o["p"][-1, 0]), float(o["p"][-1, 1])],
    )


if __name__ == "__main__":
    t0 = time.time()
    o = run_flight(SimConfig(timing=True))
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in o["metrics"].items()}, f"{time.time()-t0:.1f}s")
