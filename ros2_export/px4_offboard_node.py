"""PX4 offboard trajectory-follower template (px4_msgs, uXRCE-DDS).  TEMPLATE: not executed in this repo.

Streams OffboardControlMode + TrajectorySetpoint at 20 Hz from a pre-planned spline (results of src/planner.py exported as CSV
t,x,y,z,vx,vy,vz,yaw in ENU; converted here to PX4 NED).  Use with PX4 SITL (Gazebo) first; PX4's own controller replaces the
geometric controller of the Python sim, the VI-EKF output is fed to PX4 via /fmu/in/vehicle_visual_odometry.
"""
import csv
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from px4_msgs.msg import OffboardControlMode, TrajectorySetpoint, VehicleCommand


class OffboardNode(Node):
    def __init__(self, traj_csv="trajectory.csv"):
        super().__init__("px4_offboard")
        qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                         history=HistoryPolicy.KEEP_LAST, depth=1)
        self.mode_pub = self.create_publisher(OffboardControlMode, "/fmu/in/offboard_control_mode", qos)
        self.sp_pub = self.create_publisher(TrajectorySetpoint, "/fmu/in/trajectory_setpoint", qos)
        self.cmd_pub = self.create_publisher(VehicleCommand, "/fmu/in/vehicle_command", qos)
        with open(traj_csv) as f:
            self.traj = [tuple(map(float, r)) for r in list(csv.reader(f))[1:]]
        self.i, self.tick = 0, 0
        self.create_timer(0.05, self.step)

    def command(self, cmd, p1=0.0, p2=0.0):
        m = VehicleCommand(); m.command = cmd; m.param1 = p1; m.param2 = p2
        m.target_system = m.source_system = 1; m.target_component = m.source_component = 1; m.from_external = True
        m.timestamp = int(self.get_clock().now().nanoseconds / 1000)
        self.cmd_pub.publish(m)

    def step(self):
        stamp = int(self.get_clock().now().nanoseconds / 1000)
        om = OffboardControlMode(); om.position = True; om.velocity = True; om.timestamp = stamp
        self.mode_pub.publish(om)
        if self.tick == 10:  # after 0.5 s of setpoints: switch to offboard + arm
            self.command(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1.0, 6.0)
            self.command(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, 1.0)
        self.tick += 1
        if self.tick > 10 and self.i < len(self.traj):
            t, x, y, z, vx, vy, vz, yaw = self.traj[self.i]
            sp = TrajectorySetpoint(); sp.timestamp = stamp
            sp.position = [float(y), float(x), float(-z)]          # ENU -> NED
            sp.velocity = [float(vy), float(vx), float(-vz)]
            sp.yaw = float(1.5707963 - yaw)
            self.sp_pub.publish(sp)
            self.i += 4  # 200 Hz plan sampled at 20 Hz
        elif self.i >= len(self.traj):
            self.command(VehicleCommand.VEHICLE_CMD_NAV_LAND)


def main():
    rclpy.init(); rclpy.spin(OffboardNode())


if __name__ == "__main__":
    main()
