# GPS-Denied Autonomous Quadrotor Navigation & Obstacle-Avoidance Simulation Suite

**Visual-Inertial EKF + optical flow + A\*/spline planner**, flown closed-loop on a 6-DOF 1.2 kg quadrotor through a cluttered 3D obstacle field with a **{{mission.gps_denied_s:.0f}} s GPS outage** (t = {{mission.gps_loss_s:.0f}}–{{mission.gps_return_s:.0f}} s) and a **1.5 s camera blackout**. Pure Python / NumPy / SciPy — runs on a laptop in under two minutes. Every number below is rendered from `results/summary_metrics.json` by `src/make_readme.py`.

## Headline results

| Metric (GPS-denied window, 45 s) | IMU-only dead reckoning | VI-EKF |
|---|---|---|
| RMS horizontal error, nominal flight | {{nominal.rms_h_imu:.2f}} m | **{{nominal.rms_h_vi:.3f}} m** |
| Max horizontal error, nominal flight | {{nominal.max_h_imu:.1f}} m | {{nominal.max_h_vi:.3f}} m |
| Drift reduction, nominal flight | — | **{{nominal.drift_reduction_x:.0f}}x** |
| RMS horizontal error, Monte Carlo mean / p95 | {{monte_carlo.rms_h_imu_mean:.1f}} / {{monte_carlo.rms_h_imu_p95:.1f}} m | {{monte_carlo.rms_h_vi_mean:.3f}} / {{monte_carlo.rms_h_vi_p95:.3f}} m |
| Drift reduction, Monte Carlo median (min) | — | {{monte_carlo.drift_reduction_x_median:.0f}}x ({{monte_carlo.drift_reduction_x_min:.0f}}x) |
| Error at GPS return (t = 55 s), MC mean | {{monte_carlo.err_at_gps_return_imu_mean:.1f}} m | {{monte_carlo.err_at_gps_return_vi_mean:.2f}} m |

**Monte Carlo ({{monte_carlo.n_runs}} runs; wind {{monte_carlo.sweep.wind_mps.0}}–{{monte_carlo.sweep.wind_mps.1}} m/s, lighting/flow-noise {{monte_carlo.sweep.light_factor.0}}x–{{monte_carlo.sweep.light_factor.1}}x, blackout start {{monte_carlo.sweep.blackout_start_s.0:.0f}}–{{monte_carlo.sweep.blackout_start_s.1:.0f}} s, IMU turn-on bias {{monte_carlo.sweep.imu_turnon_bias_scale.0}}–{{monte_carlo.sweep.imu_turnon_bias_scale.1}}x, Latin-hypercube sampled)**

| Metric | Value |
|---|---|
| Landing CEP50 / CEP95 | **{{monte_carlo.landing_cep50_m:.3f}} m / {{monte_carlo.landing_cep95_m:.3f}} m** (max {{monte_carlo.landing_max_m:.3f}} m; requirement 1.5 m) |
| CEP95, nominal / degraded lighting (>{{monte_carlo.degraded_light_threshold}}x) | {{monte_carlo.landing_cep95_nominal_light_m:.3f}} m (n={{monte_carlo.n_nominal_light}}) / {{monte_carlo.landing_cep95_degraded_light_m:.3f}} m (n={{monte_carlo.n_degraded_light}}) |
| Min obstacle clearance (worst run / mean) | {{monte_carlo.min_clearance_min_m:.2f}} m / {{monte_carlo.min_clearance_mean_m:.2f}} m |
| Collisions | {{monte_carlo.collisions}} |
| **Mission pass rate** (landing < 1.5 m and zero collisions) | **{{monte_carlo.pass_rate_pct:.0f}} %** |

**Planner / mission:** {{mission.path_length_m:.0f}} m horizontal path through {{mission.n_obstacles}} obstacles (pillars + overhead slabs); planned min clearance {{planner.planned_min_clearance_m:.2f}} m (inflation radius {{planner.inflation_radius_m:.2f}} m after {{planner.replans_for_spline_overshoot}} spline-overshoot replan), v_max {{planner.v_max_mps:.2f}} m/s, a_max {{planner.a_max_mps2:.2f}} m/s², global plan in {{planner.plan_time_s:.2f}} s.

**Honest caveats**
- GPS returns at t = {{mission.gps_return_s:.0f}} s per the mission spec, so the *landing* error benefits from GPS. With GPS **never** restored, the nominal flight still lands {{nominal_no_gps_return.landing_err:.3f}} m from the pad (pass: {{nominal_no_gps_return.passed}}).
- Position is bounded because of the **mapped landmark bearings** (known map, correct data association, map error σ = 0.25 m). Optical flow alone only bounds *velocity*; position would still drift linearly (~scale-error × distance).
- The IMU-only baseline starts at t = 10 s from the EKF state **with the EKF's bias estimates frozen** (a generous baseline); it is not used for control (it would have flown off the map), only evaluated on the same flight.
- Sensor models are synthetic (no rendered imagery). Timing is pure Python on the dev machine, not a flight computer.

## Figures

![Trajectory and obstacles](figures/01_trajectory_and_obstacles.png)
*Top-down map and 3D view: true path, VI-EKF estimate, IMU-only dead reckoning, GPS-loss onset, blackout segment, min clearance ({{nominal.min_clearance:.2f}} m in this flight), 1.5 m landing zone.*

![Drift comparison and EKF bounds](figures/02_drift_comparison_and_ekf_bounds.png)
*Horizontal error (log) and per-axis errors inside ±3σ. Fraction of GPS-denied samples inside ±3σ (x/y/z): {{nominal.coverage_3sigma_xyz.0:.3f}} / {{nominal.coverage_3sigma_xyz.1:.3f}} / {{nominal.coverage_3sigma_xyz.2:.3f}}. Position σ: {{nominal.sigma_pos_pre_blackout_m:.3f}} m before blackout → {{nominal.sigma_pos_end_blackout_m:.3f}} m at its end → {{nominal.sigma_pos_recovered_m:.3f}} m three seconds after vision returns.*

![Monte Carlo landing CEP](figures/03_monte_carlo_landing_cep.png)

![Architecture and timing](figures/04_autonomy_architecture_and_timing.png)

| Task (per call) | mean | p99 | budget | margin (budget / p99) |
|---|---|---|---|---|
| EKF propagate @200 Hz | {{timing.imu_prop.mean_ms:.3f}} ms | {{timing.imu_prop.p99_ms:.3f}} ms | {{timing.imu_prop.budget_ms:.1f}} ms | {{timing.imu_prop.margin_x:.0f}}x |
| Controller @200 Hz | {{timing.control.mean_ms:.3f}} ms | {{timing.control.p99_ms:.3f}} ms | {{timing.control.budget_ms:.1f}} ms | {{timing.control.margin_x:.0f}}x |
| Flow + range update @30 Hz | {{timing.flow_range.mean_ms:.3f}} ms | {{timing.flow_range.p99_ms:.3f}} ms | {{timing.flow_range.budget_ms:.1f}} ms | {{timing.flow_range.margin_x:.0f}}x |
| Landmark update @10 Hz | {{timing.landmark.mean_ms:.3f}} ms | {{timing.landmark.p99_ms:.3f}} ms | {{timing.landmark.budget_ms:.0f}} ms | {{timing.landmark.margin_x:.0f}}x |
| Planner safety monitor @10 Hz | {{timing.planner.mean_ms:.3f}} ms | {{timing.planner.p99_ms:.3f}} ms | {{timing.planner.budget_ms:.0f}} ms | {{timing.planner.margin_x:.0f}}x |
| 200 Hz loop total | {{timing.fast_loop_total.mean_ms:.3f}} ms | {{timing.fast_loop_total.p99_ms:.3f}} ms | {{timing.fast_loop_total.budget_ms:.1f}} ms | {{timing.fast_loop_total.margin_x:.0f}}x |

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

Outputs: `results/summary_metrics.json`, `results/monte_carlo.csv` ({{monte_carlo.n_runs}} rows), `results/nominal_flight.npz`, `figures/*.png` (300 DPI). Edit `README.template.md`, not `README.md`.

## ROS 2 / PX4 export

`ros2_export/` holds an `rclpy` VI-EKF node (IMU/flow/range/GPS in, `nav_msgs/Odometry` + covariance out), a PX4 offboard trajectory node (`px4_msgs`, ENU→NED) and a launch file. It is a template, syntax-checked only — see `ros2_export/README.md` for the interface and the SITL-first deployment path.
