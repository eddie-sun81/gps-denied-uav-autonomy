# GPS-Denied Autonomous Quadrotor Navigation & Obstacle-Avoidance Simulation Suite

**Visual-Inertial EKF + optical flow + A\*/spline planner**, flown closed-loop on a 6-DOF 1.2 kg quadrotor through a cluttered 3D obstacle field with a **45 s GPS outage** (t = 10–55 s) and a **1.5 s camera blackout**. Pure Python / NumPy / SciPy — runs on a laptop in under two minutes. Every number below is rendered from `results/summary_metrics.json` by `src/make_readme.py`.

## Headline results

| Metric (GPS-denied window, 45 s) | IMU-only dead reckoning | VI-EKF |
|---|---|---|
| RMS horizontal error, nominal flight | 14.83 m | **0.110 m** |
| Max horizontal error, nominal flight | 35.9 m | 0.175 m |
| Drift reduction, nominal flight | — | **134x** |
| RMS horizontal error, Monte Carlo mean / p95 | 15.6 / 31.0 m | 0.177 / 0.298 m |
| Drift reduction, Monte Carlo median (min) | — | 81x (11x) |
| Error at GPS return (t = 55 s), MC mean | 37.2 m | 0.12 m |

**Monte Carlo (100 runs; wind 2.0–7.0 m/s, lighting/flow-noise 1.0x–2.5x, blackout start 15–50 s, IMU turn-on bias 0.5–1.5x, Latin-hypercube sampled)**

| Metric | Value |
|---|---|
| Landing CEP50 / CEP95 | **0.067 m / 0.151 m** (max 0.209 m; requirement 1.5 m) |
| CEP95, nominal / degraded lighting (>1.75x) | 0.131 m (n=50) / 0.159 m (n=50) |
| Min obstacle clearance (worst run / mean) | 0.92 m / 1.10 m |
| Collisions | 0 |
| **Mission pass rate** (landing < 1.5 m and zero collisions) | **100 %** |

**Planner / mission:** 111 m horizontal path through 33 obstacles (pillars + overhead slabs); planned min clearance 1.10 m (inflation radius 1.35 m after 1 spline-overshoot replan), v_max 2.86 m/s, a_max 3.16 m/s², global plan in 0.54 s.

**Honest caveats**
- GPS returns at t = 55 s per the mission spec, so the *landing* error benefits from GPS. With GPS **never** restored, the nominal flight still lands 0.133 m from the pad (pass: True).
- Position is bounded because of the **mapped landmark bearings** (known map, correct data association, map error σ = 0.25 m). Optical flow alone only bounds *velocity*; position would still drift linearly (~scale-error × distance).
- The IMU-only baseline starts at t = 10 s from the EKF state **with the EKF's bias estimates frozen** (a generous baseline); it is not used for control (it would have flown off the map), only evaluated on the same flight.
- Sensor models are synthetic (no rendered imagery). Timing is pure Python on the dev machine, not a flight computer.

## Figures

![Trajectory and obstacles](figures/01_trajectory_and_obstacles.png)
*Top-down map and 3D view: true path, VI-EKF estimate, IMU-only dead reckoning, GPS-loss onset, blackout segment, min clearance (1.14 m in this flight), 1.5 m landing zone.*

![Drift comparison and EKF bounds](figures/02_drift_comparison_and_ekf_bounds.png)
*Horizontal error (log) and per-axis errors inside ±3σ. Fraction of GPS-denied samples inside ±3σ (x/y/z): 0.962 / 0.984 / 1.000. Position σ: 0.074 m before blackout → 0.091 m at its end → 0.079 m three seconds after vision returns.*

![Monte Carlo landing CEP](figures/03_monte_carlo_landing_cep.png)

![Architecture and timing](figures/04_autonomy_architecture_and_timing.png)

| Task (per call) | mean | p99 | budget | margin (budget / p99) |
|---|---|---|---|---|
| EKF propagate @200 Hz | 0.044 ms | 0.049 ms | 5.0 ms | 103x |
| Controller @200 Hz | 0.057 ms | 0.063 ms | 5.0 ms | 79x |
| Flow + range update @30 Hz | 0.064 ms | 0.072 ms | 33.3 ms | 463x |
| Landmark update @10 Hz | 0.314 ms | 0.350 ms | 100 ms | 286x |
| Planner safety monitor @10 Hz | 0.163 ms | 0.181 ms | 100 ms | 554x |
| 200 Hz loop total | 0.100 ms | 0.109 ms | 5.0 ms | 46x |

## System

- `src/quadrotor_dynamics.py` — quaternion 6-DOF rigid body (RK4), X-frame mixer with thrust saturation and motor lag, linear drag, 2–7 m/s time-varying wind + gusts, cascaded position/velocity/attitude geometric controller (runs on the *estimated* state).
- `src/vision_sensors.py` — 200 Hz IMU (white noise + bias random walk + turn-on bias), 30 Hz downward optical flow scaled by a noisy laser rangefinder (per-flight scale error), 10 Hz landmark bearings with lighting-dependent noise inflation / dropout, camera blackout window, GPS.
- `src/vi_ekf.py` — 15-state error-state EKF (δp, δv, δθ, δb_g, δb_a), Joseph-form updates, χ² gating with re-acquisition, plus the IMU-only strapdown baseline.
- `src/planner.py` — 0.5 m 3D occupancy grid, obstacle inflation, A\*, line-of-sight shortcutting, clamped cubic spline timed to 60 s, v/a bounds and clearance verified (auto-replans with larger inflation if the spline overshoots), 10 Hz lookahead safety monitor.
- `src/monte_carlo.py`, `src/plots.py`, `src/make_readme.py`, `tests/test_autonomy.py` (hover trim, planned clearance, covariance symmetry/PD, bounded drift vs IMU-only, covariance recovery after blackout).

## Governing equations

Error state and propagation (body-frame attitude error, R = R̂(I+[δθ]ₓ)):

- ṗ = v, v̇ = R(f_m − b_a) + g, q̇ = ½ q ⊗ (ω_m − b_g)
- δṗ = δv, δv̇ = −R[f_m − b_a]ₓ δθ − R δb_a, δθ̇ = −[ω_m − b_g]ₓ δθ − δb_g, δḃ = random walk

Optical flow (camera on body, optical axis −z_b, range along axis d = h / R₃₃): raw flow φ = [−v_bx/d + ω_y, −v_by/d − ω_x]; the sensor de-rotates with the gyro and scales by the laser range r:  v_b,xy = −(φ − [ω_y, −ω_x]) · r.
Measurement model h(x) = (Rᵀv)_xy, H_v = Rᵀ_{1:2}, H_θ = [Rᵀv]ₓ_{1:2}.

Rangefinder: r = p_z / R₃₃, H_pz = 1/R₃₃, H_θx = p_z R₃₂ / R₃₃², H_θy = −p_z R₃₁ / R₃₃².

Landmark bearing: u_b = Rᵀ(l − p)/‖l − p‖, H_p = −Rᵀ(I − ûûᵀ)/‖l − p‖, H_θ = [u_b]ₓ, residual projected on the 2-D tangent plane.

## Reproduce

```bash
python3 -m venv .venv && .venv/bin/pip install numpy scipy matplotlib pandas pytest
.venv/bin/python run_pipeline.py      # MC + nominal flight -> results/, figures/, README.md (~1 min)
.venv/bin/python -m pytest -q         # unit tests
```

Outputs: `results/summary_metrics.json`, `results/monte_carlo.csv` (100 rows), `results/nominal_flight.npz`, `figures/*.png` (300 DPI). Edit `README.template.md`, not `README.md`.

## ROS 2 / PX4 export

`ros2_export/` holds an `rclpy` VI-EKF node (IMU/flow/range/GPS in, `nav_msgs/Odometry` + covariance out), a PX4 offboard trajectory node (`px4_msgs`, ENU→NED) and a launch file. It is a template, syntax-checked only — see `ros2_export/README.md` for the interface and the SITL-first deployment path.
