from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        Node(package="gps_denied_nav", executable="vi_ekf_node.py", name="vi_ekf", output="screen"),
        Node(package="gps_denied_nav", executable="px4_offboard_node.py", name="px4_offboard", output="screen"),
    ])
