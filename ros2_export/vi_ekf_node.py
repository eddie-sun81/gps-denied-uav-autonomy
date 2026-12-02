"""ROS 2 (rclpy) wrapper around the pure-Python VI-EKF from src/vi_ekf.py.  TEMPLATE: not executed in this repo.

Subscribes : /imu/data (sensor_msgs/Imu, 200 Hz), /flow/velocity (geometry_msgs/TwistStamped, 30 Hz, body xy, range-scaled),
             /rangefinder (sensor_msgs/Range, 30 Hz), /landmarks/bearings (custom, 10 Hz), /gps/odom (nav_msgs/Odometry)
Publishes  : /vi_ekf/odom (nav_msgs/Odometry with 6x6 pose covariance), /vi_ekf/px4_odom (px4_msgs/VehicleOdometry)
Copy src/{vi_ekf,vision_sensors,quadrotor_dynamics,world}.py next to this file (or install as a package) before building.
"""
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu, Range
from geometry_msgs.msg import TwistStamped

from vi_ekf import VIEKF
from world import World


class ViEkfNode(Node):
    def __init__(self):
        super().__init__("vi_ekf")
        self.ekf = None
        self.world = World()  # replace with the surveyed landmark map loaded from a file / SLAM back end
        self.last_imu_t = None
        self.light = 1.0
        self.create_subscription(Imu, "/imu/data", self.on_imu, qos_profile_sensor_data)
        self.create_subscription(TwistStamped, "/flow/velocity", self.on_flow, qos_profile_sensor_data)
        self.create_subscription(Range, "/rangefinder", self.on_range, qos_profile_sensor_data)
        self.create_subscription(Odometry, "/gps/odom", self.on_gps, 10)
        self.pub = self.create_publisher(Odometry, "/vi_ekf/odom", 10)
        self.last_range = 1.0

    def on_gps(self, m):
        p = m.pose.pose.position
        v = m.twist.twist.linear
        z = (np.array([p.x, p.y, p.z]), np.array([v.x, v.y, v.z]))
        if self.ekf is None:   # initialise on first GPS fix
            self.ekf = VIEKF(z[0], z[1], np.array([1.0, 0, 0, 0]), [0.5, 0.1, 0.02, 1.5e-3, 0.06], self.world)
        else:
            self.ekf.update_gps(*z)

    def on_imu(self, m):
        if self.ekf is None:
            return
        t = m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec
        if self.last_imu_t is not None:
            dt = t - self.last_imu_t
            g, a = m.angular_velocity, m.linear_acceleration
            self.ekf.predict(np.array([g.x, g.y, g.z]), np.array([a.x, a.y, a.z]), dt)
            self.publish(m.header)
        self.last_imu_t = t

    def on_range(self, m):
        self.last_range = m.range
        if self.ekf is not None:
            self.ekf.update_range(m.range)

    def on_flow(self, m):
        if self.ekf is not None:
            self.ekf.update_flow(np.array([m.twist.linear.x, m.twist.linear.y]), self.last_range, self.light)

    def publish(self, header):
        o = Odometry()
        o.header = header
        o.header.frame_id = "map"
        o.pose.pose.position.x, o.pose.pose.position.y, o.pose.pose.position.z = map(float, self.ekf.p)
        w, x, y, z = self.ekf.q
        o.pose.pose.orientation.w, o.pose.pose.orientation.x, o.pose.pose.orientation.y, o.pose.pose.orientation.z = map(float, (w, x, y, z))
        o.twist.twist.linear.x, o.twist.twist.linear.y, o.twist.twist.linear.z = map(float, self.ekf.v)
        cov = np.zeros((6, 6)); cov[:3, :3] = self.ekf.P[0:3, 0:3]; cov[3:, 3:] = self.ekf.P[6:9, 6:9]
        o.pose.covariance = cov.flatten().tolist()
        self.pub.publish(o)


def main():
    rclpy.init()
    rclpy.spin(ViEkfNode())


if __name__ == "__main__":
    main()
