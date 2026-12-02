"""Four 300-DPI report figures, generated strictly from results/ (nominal_flight.npz, monte_carlo.csv, summary_metrics.json)."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, Rectangle, FancyBboxPatch, FancyArrowPatch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

sys.path.insert(0, os.path.dirname(__file__))
from world import World

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES, FIG = os.path.join(ROOT, "results"), os.path.join(ROOT, "figures")
C = dict(true="#1b1b1b", vi="#0072b2", imu="#d55e00", gps="#cc79a7", blk="#e69f00", ok="#009e73", gray="#8c8c8c")
T_LOSS, T_BACK = 10.0, 55.0
plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10, "legend.fontsize": 9,
                     "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 100})


def load():
    d = np.load(os.path.join(RES, "nominal_flight.npz"))
    df = pd.read_csv(os.path.join(RES, "monte_carlo.csv"))
    with open(os.path.join(RES, "summary_metrics.json")) as f:
        s = json.load(f)
    return d, df, s


def _box3d(ax, cx, cy, cz, hx, hy, hz, color="tab:orange"):
    x, y, z = [cx - hx, cx + hx], [cy - hy, cy + hy], [cz - hz, cz + hz]
    v = np.array([[a, b, c] for a in x for b in y for c in z])
    faces = [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]]
    ax.add_collection3d(Poly3DCollection([v[f] for f in faces], facecolor=color, edgecolor="k", alpha=0.35, linewidths=0.3))


def fig1(d, s, world):
    t, p, pe, pi = d["t"], d["p"], d["pe"], d["pimu"]
    fig = plt.figure(figsize=(16, 7.6))
    ax = fig.add_axes([0.04, 0.17, 0.46, 0.76])
    ax3 = fig.add_axes([0.50, 0.04, 0.50, 0.84], projection="3d")
    for cx, cy, r, h in world.pillars:
        ax.add_patch(Circle((cx, cy), r, fc="#9a9a9a", ec="k", lw=0.6, zorder=2))
    for cx, cy, cz, hx, hy, hz in world.slabs:
        ax.add_patch(Rectangle((cx - hx, cy - hy), 2 * hx, 2 * hy, fc="#f2c28b", ec="#b36b00", hatch="//", alpha=0.6, lw=0.8, zorder=2))
    ax.scatter(world.landmarks[:, 0], world.landmarks[:, 1], s=5, c="#2ca02c", alpha=0.55, zorder=3, label="Mapped visual landmarks")
    ax.plot(p[:, 0], p[:, 1], c=C["true"], lw=2.2, zorder=6, label="True trajectory")
    ax.plot(pe[:, 0], pe[:, 1], c=C["vi"], lw=1.4, ls="--", zorder=7, label="VI-EKF estimate")
    ax.plot(pi[:, 0], pi[:, 1], c=C["imu"], lw=1.4, zorder=5, label="IMU-only dead reckoning")
    b0, b1 = d["cfg_blackout"]
    m = (t >= b0) & (t < b1)
    ax.plot(p[m, 0], p[m, 1], c=C["blk"], lw=6, solid_capstyle="round", zorder=8, label=f"Camera blackout ({b0:.0f}–{b1:.1f} s)")
    i10 = np.searchsorted(t, T_LOSS)
    ax.scatter(*p[i10, :2], marker="X", s=130, c=C["gps"], ec="k", zorder=9, label="GPS loss onset (t = 10 s)")
    i55 = np.searchsorted(t, T_BACK)
    ax.scatter(*p[i55, :2], marker="P", s=110, c=C["ok"], ec="k", zorder=9, label="GPS restored (t = 55 s)")
    clr = world.clearance(p)
    air = p[:, 2] > 0.3
    ic = np.argmin(np.where(air, clr, 1e9))
    ax.annotate(f"min clearance\n{clr[ic]:.2f} m", xy=p[ic, :2], xytext=(p[ic, 0] - 3, p[ic, 1] + 12.5), fontsize=9,
                arrowprops=dict(arrowstyle="->", color="k"), bbox=dict(boxstyle="round", fc="w", ec="k"), zorder=10)
    ax.scatter(*p[ic, :2], s=60, c="r", zorder=9)
    ax.scatter(*world.start, marker="s", s=60, c="k", zorder=9)
    ax.annotate("launch", xy=world.start, xytext=(1.5, -4.2), fontsize=9)
    ax.add_patch(Circle(world.goal, 1.5, fc="none", ec=C["ok"], lw=2.2, zorder=9))
    ax.scatter(*p[-1, :2], marker="*", s=120, c="gold", ec="k", zorder=10)
    ax.annotate("1.5 m landing zone", xy=world.goal + [1.1, 1.1], xytext=(world.goal[0] - 15, world.goal[1] + 9.5), fontsize=9,
                arrowprops=dict(arrowstyle="->", color=C["ok"]), bbox=dict(boxstyle="round", fc="w", ec=C["ok"]), zorder=10)
    ax.set_xlim(-5, 72); ax.set_ylim(-24, 24); ax.set_aspect("equal")
    ax.set_xlabel("x East (m)"); ax.set_ylabel("y North (m)")
    ax.set_title("(a) Top-down mission map (grey = pillars, hatched = overhead slabs flown under)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, frameon=False)
    ax.text(0.99, 0.015, "IMU-only path clipped at map edge", transform=ax.transAxes, ha="right", fontsize=8, color=C["imu"])
    # 3D
    for cx, cy, r, h in world.pillars:
        th, zz = np.meshgrid(np.linspace(0, 2 * np.pi, 20), np.linspace(0, 7, 2))
        ax3.plot_surface(cx + r * np.cos(th), cy + r * np.sin(th), zz, color="#9a9a9a", alpha=0.35, linewidth=0, shade=False)
    for sl in world.slabs:
        _box3d(ax3, *sl)
    ax3.plot(*p.T, c=C["true"], lw=2.2, label="True")
    ax3.plot(*pe.T, c=C["vi"], lw=1.3, ls="--", label="VI-EKF")
    ax3.plot(*pi.T, c=C["imu"], lw=1.3, label="IMU-only")
    ax3.plot(*p[m].T, c=C["blk"], lw=5)
    ax3.scatter(*p[i10], marker="X", s=90, c=C["gps"], ec="k")
    ax3.scatter(*p[-1], marker="*", s=110, c="gold", ec="k")
    ax3.set_xlim(-5, 72); ax3.set_ylim(-24, 24); ax3.set_zlim(0, 7); ax3.set_box_aspect((77, 48, 20))
    ax3.view_init(elev=28, azim=-62)
    ax3.set_xlabel("x (m)"); ax3.set_ylabel("y (m)"); ax3.set_zlabel("z (m)")
    ax3.set_title("(b) 3D perspective", y=0.98); ax3.legend(loc="lower left", bbox_to_anchor=(0.0, 0.05))
    fig.suptitle("GPS-denied quadrotor mission through a cluttered obstacle field (nominal flight, 5 m/s wind)", fontsize=13, y=0.99)
    fig.savefig(os.path.join(FIG, "01_trajectory_and_obstacles.png"), dpi=300)
    plt.close(fig)


def fig2(d, s):
    t, p, pe, pi, sig = d["t"], d["p"], d["pe"], d["pimu"], d["sig"]
    b0, b1 = d["cfg_blackout"]
    e_vi = np.linalg.norm((pe - p)[:, :2], axis=1)
    e_imu = np.linalg.norm((pi - p)[:, :2], axis=1)
    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1], hspace=0.38, wspace=0.28)

    def shade(ax):
        ax.axvspan(T_LOSS, T_BACK, color=C["imu"], alpha=0.07, lw=0)
        ax.axvspan(b0, b1, color=C["blk"], alpha=0.55, lw=0)
    ax = fig.add_subplot(gs[0, :])
    shade(ax)
    ax.semilogy(t, np.maximum(e_imu, 1e-3), c=C["imu"], lw=1.8, label="IMU-only dead reckoning")
    ax.semilogy(t, np.maximum(e_vi, 1e-3), c=C["vi"], lw=1.4, label="VI-EKF (closed loop)")
    ax.set_xlim(0, 60); ax.set_ylim(1e-3, 1e2)
    ax.set_xlabel("time (s)"); ax.set_ylabel("horizontal position error (m, log)")
    n = s["nominal"]
    ax.set_title("(a) Horizontal position error: IMU-only runaway vs bounded VI-EKF")
    ax.text(0.012, 0.04, f"GPS-denied RMS:  IMU-only {n['rms_h_imu']:.2f} m   |   VI-EKF {n['rms_h_vi']:.3f} m   |   {n['drift_reduction_x']:.0f}x reduction",
            transform=ax.transAxes, fontsize=10, bbox=dict(fc="w", ec="k", boxstyle="round"))
    h, l = ax.get_legend_handles_labels()
    from matplotlib.patches import Patch
    h += [Patch(fc=C["imu"], alpha=0.15), Patch(fc=C["blk"], alpha=0.55)]
    l += ["GPS-denied window (10–55 s)", f"Camera blackout ({b0:.0f}–{b1:.1f} s)"]
    ax.legend(h, l, loc="upper left", ncol=2, frameon=True)
    for i, nm in enumerate("xyz"):
        a = fig.add_subplot(gs[1, i])
        shade(a)
        err = (pe - p)[:, i]
        a.fill_between(t, -3 * sig[:, i], 3 * sig[:, i], color=C["vi"], alpha=0.18, lw=0, label="±3σ (EKF covariance)")
        a.plot(t, err, c=C["vi"], lw=0.8, label="estimation error")
        a.set_xlim(0, 60)
        lim = max(3 * sig[t > 5, i].max(), np.abs(err[t > 5]).max()) * 1.25
        a.set_ylim(-lim, lim)
        a.set_xlabel("time (s)"); a.set_ylabel(f"{nm} error (m)")
        a.set_title(f"(b{i+1}) {nm.upper()}-axis error inside ±3σ")
        if i == 0:
            a.legend(loc="lower left", fontsize=8)
    fig.suptitle("Drift comparison and VI-EKF consistency (nominal flight)", fontsize=13, y=0.96)
    fig.savefig(os.path.join(FIG, "02_drift_comparison_and_ekf_bounds.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig3(df, s):
    mc = s["monte_carlo"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 6.6), gridspec_kw=dict(width_ratios=[1, 1.05], wspace=0.22))
    dx, dy = df.final_x - 46.0, df.final_y - 4.0
    deg = df.degraded.values
    kw = dict(s=26, ec="k", lw=0.4, zorder=5)
    a.scatter(dx[~deg], dy[~deg], c=C["vi"], label=f"nominal lighting (n={int((~deg).sum())})", **kw)
    a.scatter(dx[deg], dy[deg], c=C["imu"], marker="^", label=f"degraded lighting >{mc['degraded_light_threshold']}x (n={int(deg.sum())})", **kw)
    for r, c, ls, lab in [(1.5, "r", "-", "1.5 m requirement"), (mc["landing_cep95_m"], C["ok"], "--", f"CEP95 = {mc['landing_cep95_m']:.2f} m"),
                          (mc["landing_cep50_m"], C["blk"], "--", f"CEP50 = {mc['landing_cep50_m']:.2f} m")]:
        a.add_patch(Circle((0, 0), r, fc="none", ec=c, ls=ls, lw=2, label=lab, zorder=4))
    a.set_xlim(-2.6, 2.6); a.set_ylim(-2.6, 2.6); a.set_aspect("equal")
    a.set_xlabel("landing error East (m)"); a.set_ylabel("landing error North (m)")
    a.set_title(f"(a) Final landing dispersion, {mc['n_runs']} Monte Carlo runs  (pass rate {mc['pass_rate_pct']:.0f} %)")
    a.add_patch(Rectangle((-0.3, -0.3), 0.6, 0.6, fc="none", ec="k", lw=0.8, zorder=6))
    ins = a.inset_axes([0.725, 0.725, 0.26, 0.26])
    ins.scatter(dx[~deg], dy[~deg], c=C["vi"], s=12, ec="k", lw=0.3, zorder=5)
    ins.scatter(dx[deg], dy[deg], c=C["imu"], marker="^", s=12, ec="k", lw=0.3, zorder=5)
    for r, c in [(mc["landing_cep95_m"], C["ok"]), (mc["landing_cep50_m"], C["blk"])]:
        ins.add_patch(Circle((0, 0), r, fc="none", ec=c, ls="--", lw=1.6))
    ins.set_xlim(-0.3, 0.3); ins.set_ylim(-0.3, 0.3); ins.set_aspect("equal"); ins.set_title("zoom ±0.3 m", fontsize=8, pad=2)
    ins.tick_params(labelsize=7)
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
    # CDFs
    def cdf(x):
        x = np.sort(x)
        return x, np.arange(1, len(x) + 1) / len(x)
    for mask, name, col in [(~deg, "nominal lighting", C["vi"]), (deg, "degraded lighting", C["imu"])]:
        x, y = cdf(df.landing_err[mask]); b.step(x, y, where="post", c=col, lw=2, label=f"landing error, {name}")
        x, y = cdf(df.rms_h_vi[mask]); b.step(x, y, where="post", c=col, lw=1.6, ls=":", label=f"RMS nav error (GPS-denied), {name}")
    b.axvline(1.5, c="r", lw=1.5); b.text(1.4, 0.05, "1.5 m requirement", color="r", rotation=90, ha="right", fontsize=9)
    b.set_xscale("log"); b.set_xlim(0.02, 3); b.set_ylim(0, 1.02)
    b.set_xlabel("error (m, log scale)"); b.set_ylabel("cumulative probability")
    b.set_title("(b) Error CDF: nominal vs degraded lighting (all runs include a 1.5 s blackout)")
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=1, frameon=False)
    fig.savefig(os.path.join(FIG, "03_monte_carlo_landing_cep.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def _box(ax, x, y, w, h, text, fc, fs=8.5, bold=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8", fc=fc, ec="k", lw=1.0, zorder=3))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, zorder=4, fontweight=bold or "normal", linespacing=1.35)


def _arrow(ax, a, b, color="k", rad=0.0, label=None, lpos=None, fs=8):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=13, color=color, lw=1.5, connectionstyle=f"arc3,rad={rad}", zorder=2))
    if label:
        ax.text(*lpos, label, fontsize=fs, ha="center", va="center", color=color, bbox=dict(fc="w", ec="none", pad=1), zorder=5)


def fig4(s):
    fig = plt.figure(figsize=(15, 11.5))
    ax = fig.add_axes([0.02, 0.43, 0.96, 0.52]); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 42)
    ax.set_title("(a) Multi-rate sensor-fusion & planning architecture", fontsize=12, loc="left")
    sens = [("IMU  —  200 Hz\ngyro + accel (noise, bias RW)", "#fde9d9", 34), ("Downward camera optical flow — 30 Hz\n(de-rotated, scaled by range)", "#fff2cc", 26.5),
            ("Laser rangefinder — 30 Hz\n(height / scale)", "#fff2cc", 19), ("Landmark bearing camera — 10 Hz\n(mapped features, low-light noise)", "#fff2cc", 11.5),
            ("GPS — 10 Hz\n(only t<10 s and t>55 s)", "#eeeeee", 4)]
    for txt, col, y in sens:
        _box(ax, 1, y, 23, 5.6, txt, col)
        _arrow(ax, (24.6, y + 2.8), (33.4, 21.0 + (y - 19) * 0.25))
    ax.text(12.5, 40.6, "SENSORS", ha="center", fontweight="bold", fontsize=10)
    _box(ax, 34, 5, 25, 33, "VI-EKF  (15-state error-state)\n\nδp, δv, δθ, δb_g, δb_a\n\nPROPAGATE @ 200 Hz\nstrapdown IMU + Φ, Q\n\nUPDATE @ 30 Hz\noptical-flow velocity, range\n\nUPDATE @ 10 Hz\nlandmark bearings (χ² gated)\n\nUPDATE @ 10 Hz (when available)\nGPS pos / vel\n\nJoseph-form covariance", "#dbe9f6", fs=8.8, bold="normal")
    ax.text(46.5, 40.6, "ESTIMATION", ha="center", fontweight="bold", fontsize=10)
    ax.text(77, 40.6, "PLANNING & CONTROL", ha="center", fontweight="bold", fontsize=10)
    _box(ax, 66, 29, 22, 9.2, "PLANNER — 10 Hz tick\nglobal: 3D A* + inflation +\ncubic-spline (v, a bounded)\nlocal: lookahead safety monitor", "#e2f0d9")
    _box(ax, 66, 15.5, 22, 8, "GEOMETRIC CONTROLLER — 200 Hz\npos → vel → attitude (SO(3))", "#e2f0d9")
    _box(ax, 66, 3, 22, 8, "MOTOR MIXER + 6-DOF PLANT\nsaturation, lag, drag, wind", "#f4cccc")
    _arrow(ax, (59.6, 33.6), (65.4, 33.6), label="p̂, v̂, q̂", lpos=(62.5, 36.0))
    _arrow(ax, (59.6, 19.5), (65.4, 19.5), label="p̂, v̂, q̂, ω̂", lpos=(62.5, 22.0))
    _arrow(ax, (77, 28.6), (77, 24.1), label="ref (p, v, a, ψ)", lpos=(83.5, 26.3))
    _arrow(ax, (77, 15.0), (77, 11.6), label="T, M", lpos=(80, 13.3))
    _arrow(ax, (88.8, 7), (96, 7))
    ax.plot([96, 96], [7, -0.2], c="k", lw=1.5, zorder=2); ax.plot([96, 12.5], [-0.2, -0.2], c="k", lw=1.5, zorder=2)
    ax.annotate("", xy=(12.5, 3.4), xytext=(12.5, -0.2), arrowprops=dict(arrowstyle="-|>", color="k", lw=1.5))
    ax.text(55, -1.7, "true vehicle motion drives all sensors (closed loop)", ha="center", fontsize=8.5, style="italic")
    ax.set_ylim(-3, 42)
    # timing bars
    bx = fig.add_axes([0.20, 0.07, 0.74, 0.28])
    T = s["timing"]
    rows = [("fast_loop_total", "200 Hz loop total\n(EKF propagate + control)"), ("imu_prop", "EKF propagate + IMU (200 Hz)"),
            ("control", "Geometric controller (200 Hz)"), ("flow_range", "Flow + range update (30 Hz)"),
            ("landmark", "Landmark update (10 Hz)"), ("planner", "Planner safety monitor (10 Hz)")]
    y = np.arange(len(rows))[::-1]
    mean = np.array([T[k]["mean_ms"] for k, _ in rows]); p99 = np.array([T[k]["p99_ms"] for k, _ in rows])
    bud = np.array([T[k]["budget_ms"] for k, _ in rows]); mar = np.array([T[k]["margin_x"] for k, _ in rows])
    bx.barh(y + 0.2, mean, height=0.36, color=C["vi"], label="mean")
    bx.barh(y - 0.2, p99, height=0.36, color=C["blk"], label="99th percentile")
    bx.scatter(bud, y, marker="|", s=900, c="r", linewidths=2.5, zorder=5, label="real-time budget (period)")
    for yi, m_, b_ in zip(y, mar, bud):
        bx.text(b_ * 1.25, yi, f"{m_:.0f}x margin", va="center", fontsize=9, color="r", fontweight="bold")
    bx.set_xscale("log"); bx.set_xlim(1e-3, 600)
    bx.set_yticks(y); bx.set_yticklabels([r[1] for r in rows])
    bx.set_xlabel("measured execution time per call (ms, log scale)")
    bx.set_title("(b) Measured loop timing vs real-time budget (this run: pure Python on the dev machine)", fontsize=12, loc="left")
    bx.legend(loc="upper right", fontsize=9)
    fig.savefig(os.path.join(FIG, "04_autonomy_architecture_and_timing.png"), dpi=300)
    plt.close(fig)


def main():
    os.makedirs(FIG, exist_ok=True)
    d, df, s = load()
    d = {k: d[k] for k in d.files}
    d["cfg_blackout"] = s["mission"]["blackout_nominal_s"]
    world = World()
    fig1(d, s, world); fig2(d, s); fig3(df, s); fig4(s)
    print("figures written:", sorted(os.listdir(FIG)))


if __name__ == "__main__":
    main()
