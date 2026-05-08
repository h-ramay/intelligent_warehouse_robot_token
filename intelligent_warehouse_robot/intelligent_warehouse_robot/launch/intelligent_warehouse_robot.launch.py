"""
Launch File — intelligent_warehouse_robot
Leeds Beckett University | Intelligent Systems & Robotics (Level 7)

Launches all three robot nodes plus the Gazebo ↔ ROS2 bridge:
  1. sensor_fusion_node   — LIDAR + odometry → /fused_state
  2. rl_navigation_node   — Q-Learning controller → /cmd_vel
  3. safety_monitor_node  — Emergency stop safety layer

Usage:
    ros2 launch intelligent_warehouse_robot intelligent_warehouse_robot.launch.py
"""

from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([

        # ── Sensor Fusion Node ─────────────────────────────────────────────────
        Node(
            package='intelligent_warehouse_robot',
            executable='sensor_fusion_node',
            name='sensor_fusion',
            output='screen',
        ),

        # ── RL Navigation Node ────────────────────────────────────────────────
        Node(
            package='intelligent_warehouse_robot',
            executable='rl_navigation_node',
            name='rl_navigator',
            output='screen',
        ),

        # ── Safety Monitor Node ───────────────────────────────────────────────
        Node(
            package='intelligent_warehouse_robot',
            executable='safety_monitor_node',
            name='safety_monitor',
            output='screen',
        ),
    ])
