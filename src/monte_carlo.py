"""100-run Monte Carlo dispersion sweep + nominal-flight artefacts -> results/summary_metrics.json, monte_carlo.csv."""
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import qmc

sys.path.insert(0, os.path.dirname(__file__))
import simulation as sim
from simulation import SimConfig, run_flight, get_world_plan, T_GPS_LOSS, T_GPS_BACK

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
N_RUNS = 100
DEGRADED_LIGHT = 1.75   # runs with lighting factor above this are labelled "degraded"


def sample_configs(n=N_RUNS, seed=2024):
    u = qmc.LatinHypercube(d=4, seed=seed).random(n)
    cfgs = []
    for i in range(n):
        cfgs.append(SimConfig(seed=1000 + i, wind_peak=2.0 + 5.0 * u[i, 0], light=1.0 + 1.5 * u[i, 1],
                              blackout_start=15.0 + 35.0 * u[i, 2], bias_scale=0.5 + 1.0 * u[i, 3]))
    return cfgs


def _worker(cfg):
    o = run_flight(cfg)
    m = o["metrics"]
    d = dict(run=cfg.seed - 1000, wind_peak=cfg.wind_peak, light=cfg.light, blackout_start=cfg.blackout_start,
             bias_scale=cfg.bias_scale, degraded=cfg.light > DEGRADED_LIGHT)
    d.update(m)
    d["final_x"], d["final_y"] = m["final_xy"]
    d.pop("final_xy")
    d["ekf_rejects"] = o["ekf_rejects"]
    d["max_sig_pos_blackout_window"] = float(o["sig"][(o["t"] >= cfg.blackout_start) & (o["t"] < cfg.blackout_start + cfg.blackout_dur + 3), :2].max())
    return d


def timing_stats(tm):
    budgets = dict(imu_prop=5e-3, control=5e-3, flow_range=1 / 30, landmark=0.1, planner=0.1)
    out = {}
    for k, b in budgets.items():
        a = np.asarray(tm[k])
        out[k] = dict(mean_ms=float(a.mean() * 1e3), p99_ms=float(np.percentile(a, 99) * 1e3), max_ms=float(a.max() * 1e3),
                      budget_ms=b * 1e3, margin_x=float(b / np.percentile(a, 99)), n=int(len(a)))
    loop = np.asarray(tm["imu_prop"]) + np.asarray(tm["control"])
    out["fast_loop_total"] = dict(mean_ms=float(loop.mean() * 1e3), p99_ms=float(np.percentile(loop, 99) * 1e3),
                                  max_ms=float(loop.max() * 1e3), budget_ms=5.0, margin_x=float(5e-3 / np.percentile(loop, 99)), n=int(len(loop)))
    return out


def main(n_runs=N_RUNS, procs=None):
    os.makedirs(RES, exist_ok=True)
    t0 = time.time()
    world, plan = get_world_plan()
    # ---- nominal flight (with timing) + GPS-never-restored variant
    nom = run_flight(SimConfig(seed=1, wind_peak=5.0, light=1.0, blackout_start=32.0, timing=True))
    nogps = run_flight(SimConfig(seed=1, wind_peak=5.0, light=1.0, blackout_start=32.0, gps_restore=False))
    np.savez_compressed(os.path.join(RES, "nominal_flight.npz"), **{k: v for k, v in nom.items()
                        if isinstance(v, np.ndarray)}, plan_pos=plan["pos"], plan_waypoints=plan["waypoints"],
                        t_plan=plan["t"])
    # ---- Monte Carlo
    cfgs = sample_configs(n_runs)
    ctx = mp.get_context("fork")
    with ctx.Pool(procs or max(1, min(os.cpu_count() - 1, 8))) as pool:
        rows = pool.map(_worker, cfgs, chunksize=1)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "monte_carlo.csv"), index=False)

    land = df["landing_err"].values
    cep50, cep95 = float(np.percentile(land, 50)), float(np.percentile(land, 95))
    t = nom["t"]
    sig = nom["sig"]
    den = (t >= T_GPS_LOSS) & (t < T_GPS_BACK)
    e = nom["pe"] - nom["p"]
    b0 = nom["cfg"]["blackout_start"]
    pre = (t > b0 - 1.0) & (t < b0)
    post = (t > b0 + 1.5 + 3.0) & (t < b0 + 1.5 + 4.0)
    inb = (t >= b0) & (t < b0 + 1.5 + 0.01)
    trp = lambda m: np.sqrt((sig[m, 0] ** 2 + sig[m, 1] ** 2 + sig[m, 2] ** 2).mean())
    summary = dict(
        mission=dict(duration_s=60.0, gps_loss_s=T_GPS_LOSS, gps_return_s=T_GPS_BACK, gps_denied_s=T_GPS_BACK - T_GPS_LOSS,
                     blackout_nominal_s=[b0, b0 + 1.5], mass_kg=1.2, path_length_m=plan["path_length_m"],
                     n_obstacles=int(len(world.pillars) + len(world.slabs)), n_landmarks=int(len(world.landmarks))),
        planner=dict(planned_min_clearance_m=plan["min_clearance"], inflation_radius_m=plan["r_infl"], v_max_mps=plan["v_max"],
                     a_max_mps2=plan["a_max"], plan_time_s=plan["plan_time_s"], n_waypoints=plan["n_waypoints"],
                     replans_for_spline_overshoot=plan["replans"]),
        nominal=dict(nom["metrics"], wind_peak_mps=5.0, drift_reduction_x=nom["metrics"]["rms_h_imu"] / nom["metrics"]["rms_h_vi"],
                     ekf_rejects=int(nom["ekf_rejects"]), min_P_eig=float(nom["P_min_eig"].min()),
                     max_P_asymmetry=float(nom["P_asym"].max()),
                     coverage_3sigma_xyz=[float(np.mean(np.abs(e[den, i]) < 3 * sig[den, i])) for i in range(3)],
                     sigma_pos_pre_blackout_m=float(trp(pre)), sigma_pos_end_blackout_m=float(trp(np.arange(len(t)) == np.flatnonzero(inb)[-1])),
                     sigma_pos_recovered_m=float(trp(post)), monitor_min_clearance_m=nom["monitor_min_clearance"],
                     landmarks_per_frame_mean=float(nom["n_lm"][:, 1].mean())),
        nominal_no_gps_return=dict(nogps["metrics"]),
        monte_carlo=dict(
            n_runs=int(len(df)),
            rms_h_vi_mean=float(df.rms_h_vi.mean()), rms_h_vi_median=float(df.rms_h_vi.median()), rms_h_vi_p95=float(df.rms_h_vi.quantile(.95)),
            rms_h_vi_max=float(df.rms_h_vi.max()),
            rms_h_imu_mean=float(df.rms_h_imu.mean()), rms_h_imu_median=float(df.rms_h_imu.median()), rms_h_imu_p95=float(df.rms_h_imu.quantile(.95)),
            drift_reduction_x_median=float((df.rms_h_imu / df.rms_h_vi).median()),
            drift_reduction_x_min=float((df.rms_h_imu / df.rms_h_vi).min()),
            err_at_gps_return_vi_mean=float(df.err_vi_at_gps_return.mean()), err_at_gps_return_imu_mean=float(df.err_imu_at_gps_return.mean()),
            landing_cep50_m=cep50, landing_cep95_m=cep95, landing_max_m=float(land.max()),
            min_clearance_min_m=float(df.min_clearance.min()), min_clearance_mean_m=float(df.min_clearance.mean()),
            collisions=int(df.collision.sum()), pass_rate_pct=float(100 * df.passed.mean()), requirement_landing_m=1.5,
            n_nominal_light=int((~df.degraded).sum()), n_degraded_light=int(df.degraded.sum()),
            landing_cep95_nominal_light_m=float(np.percentile(land[~df.degraded], 95)),
            landing_cep95_degraded_light_m=float(np.percentile(land[df.degraded], 95)) if df.degraded.any() else None,
            rms_h_vi_mean_nominal_light=float(df.rms_h_vi[~df.degraded].mean()),
            rms_h_vi_mean_degraded_light=float(df.rms_h_vi[df.degraded].mean()) if df.degraded.any() else None,
            degraded_light_threshold=DEGRADED_LIGHT,
            sweep=dict(wind_mps=[2.0, 7.0], light_factor=[1.0, 2.5], blackout_start_s=[15.0, 50.0], blackout_dur_s=1.5,
                       imu_turnon_bias_scale=[0.5, 1.5])),
        timing=timing_stats(nom["timing"]),
        wallclock_s=time.time() - t0,
    )
    with open(os.path.join(RES, "summary_metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    s = main()
    print(json.dumps(s["monte_carlo"], indent=1))
    print(f"done in {s['wallclock_s']:.0f}s")
