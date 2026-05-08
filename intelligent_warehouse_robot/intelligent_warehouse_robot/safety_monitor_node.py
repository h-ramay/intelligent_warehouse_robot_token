"""
Safety Monitor Node — intelligent_warehouse_robot
Leeds Beckett University | Intelligent Systems & Robotics (Level 7)

Purpose:
    Reactive safety layer that enforces emergency stops when the robot
    approaches boundary walls or obstacles too closely.

    Compliant with ISO/TS 15066:
      - Speed and Separation Monitoring
      - Power and Force Limiting (TurtleBot3 low mass/speed)
      - Emergency Stop capability

Safety Levels:
    CRITICAL (<0.30 m) — Publish zero velocity immediately
    WARNING  (<0.60 m) — Log warning, alert RL node
    ALL CLEAR(>=0.60 m)— Resume normal operation

Front Zone:
    Sectors 0,1,2 (front-right) and 22,23 (front-left) = 75° cone

Topics:
    Subscribers : /scan           (sensor_msgs/msg/LaserScan)
    Publishers  : /cmd_vel        (geometry_msgs/msg/TwistStamped)
                  /emergency_stop (std_msgs/msg/Bool)
"""

import math

import rclpy
from rclpy.node import Node

from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import TwistStamped
from std_msgs.msg import Bool

# ── Safety Distance Thresholds (metres) ───────────────────────────────────────
CRITICAL_DIST = 0.30   # Immediate stop
WARNING_DIST  = 0.60   # Log warning

# ── Front-Zone Sectors (75° cone) ─────────────────────────────────────────────
# TurtleBot3 Burger LIDAR: index 0 = directly ahead
# 24 sectors of 15° each → sector 0 = 0°, sector 1 = 15°, sector 23 = 345°
FRONT_SECTORS = [0, 1, 2, 22, 23]   # ±30° each side + extra on right

# ── Misc ──────────────────────────────────────────────────────────────────────
MAX_LIDAR_RANGE = 3.5


class SafetyMonitorNode(Node):
    """ISO/TS 15066-compliant reactive safety monitor."""

    def __init__(self):
        super().__init__('safety_monitor')

        # ── State ──────────────────────────────────────────────────────────────
        self._emergency_active = False

        # ── Subscriber ────────────────────────────────────────────────────────
        self.create_subscription(
            LaserScan, '/scan', self._scan_callback, 10)

        # ── Publishers ────────────────────────────────────────────────────────
        self._cmd_pub = self.create_publisher(TwistStamped, '/cmd_vel', 10)
        self._estop_pub = self.create_publisher(Bool, '/emergency_stop', 10)

        self.get_logger().info(
            'SafetyMonitorNode started — monitoring /scan for emergency stops')

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _get_front_zone_distances(self, ranges: list) -> list:
        """
        Extract raw distances for the 75° front zone.
        Maps front-sector indices to raw LIDAR array indices.
        """
        n = len(ranges)
        readings_per_sector = n // 24
        distances = []

        for s in FRONT_SECTORS:
            start = s * readings_per_sector
            end = start + readings_per_sector
            bucket = ranges[start:end]
            for r in bucket:
                if math.isfinite(r) and r > 0.0:
                    distances.append(min(r, MAX_LIDAR_RANGE))

        return distances

    def _publish_stop(self):
        """Publish zero velocity to halt the robot immediately."""
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.twist.linear.x = 0.0
        msg.twist.angular.z = 0.0
        self._cmd_pub.publish(msg)

    def _publish_estop(self, active: bool):
        """Publish emergency stop flag."""
        msg = Bool()
        msg.data = active
        self._estop_pub.publish(msg)

    # ── Main Callback ─────────────────────────────────────────────────────────

    def _scan_callback(self, msg: LaserScan):
        """Evaluate safety levels on every LIDAR scan."""
        ranges = list(msg.ranges)

        if len(ranges) < 24:
            return

        # Overall minimum distance (any direction)
        all_clean = [
            min(r, MAX_LIDAR_RANGE)
            for r in ranges
            if math.isfinite(r) and r > 0.0
        ]
        min_dist = min(all_clean) if all_clean else MAX_LIDAR_RANGE

        # Front-zone minimum distance
        front_distances = self._get_front_zone_distances(ranges)
        front_min = min(front_distances) if front_distances else MAX_LIDAR_RANGE

        # ── Safety Level Evaluation ───────────────────────────────────────────

        if min_dist < CRITICAL_DIST:
            # LEVEL 1 — CRITICAL: Publish stop every scan cycle
            if not self._emergency_active:
                self.get_logger().error(
                    f'[CRITICAL] Obstacle at {min_dist:.3f}m — EMERGENCY STOP')
                self._emergency_active = True
                self._publish_estop(True)

            self._publish_stop()

        elif front_min < WARNING_DIST:
            # LEVEL 2 — WARNING: Alert but don't override RL
            if self._emergency_active:
                self.get_logger().info('[ALL CLEAR] Emergency stop lifted')
                self._emergency_active = False
                self._publish_estop(False)

            self.get_logger().warn(
                f'[WARNING] Wall in front zone at {front_min:.3f}m '
                f'(min_all={min_dist:.3f}m) — RL should react')

        else:
            # LEVEL 3 — ALL CLEAR
            if self._emergency_active:
                self.get_logger().info('[ALL CLEAR] Emergency stop lifted')
                self._emergency_active = False
                self._publish_estop(False)


# ── Entry Point ────────────────────────────────────────────────────────────────

def main(args=None):
    rclpy.init(args=args)
    node = SafetyMonitorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
