# ros2_export — ROS 2 / PX4 deployment template

**Not built or run in this repo** (no ROS 2/Gazebo/PX4 on macOS ARM64). Files are syntax-checked only.

| File | Role |
|---|---|
| `vi_ekf_node.py` | rclpy node wrapping `src/vi_ekf.py`; IMU 200 Hz propagate, flow/range/GPS updates, publishes `nav_msgs/Odometry` + covariance |
| `px4_offboard_node.py` | PX4 offboard follower: `OffboardControlMode` + `TrajectorySetpoint` (ENU→NED) from the planned spline, then land |
| `launch/gps_denied_nav.launch.py` | launches both nodes |

Interface contract: IMU `/imu/data`, flow `/flow/velocity` (body xy, range-scaled), `/rangefinder`, `/gps/odom`; output `/vi_ekf/odom`.
Landmark-bearing subscription needs a custom message (id + unit bearing) and a real map/SLAM back end. To deploy: copy `src/{vi_ekf,vision_sensors,quadrotor_dynamics,world}.py` into the package, port the EKF hot path to C++/numba if the target CPU is slower than the dev machine, validate in PX4 SITL first.
