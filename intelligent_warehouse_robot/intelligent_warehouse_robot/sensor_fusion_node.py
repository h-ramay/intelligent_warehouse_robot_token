"""
Sensor Fusion Node — intelligent_warehouse_robot
Leeds Beckett University | Intelligent Systems & Robotics (Level 7)

Purpose:
    Fuses 360-degree LIDAR readings and odometry into a unified
    27-element state vector for the RL navigation node.

State Vector:
    [sector_0 .. sector_23, x, y, vx]
    - 24 sectors of 15° each (weighted: 0.7 * min + 0.3 * mean)
    - x, y robot position (metres)
    - vx robot forward velocity (m/s)

Topics:
    Subscribers : /scan  (sensor_msgs/msg/LaserScan)
                  /odom  (nav_msgs/msg/Odometry)
    Publishers  : /fused_state (std_msgs/msg/Float32MultiArray)
"""

import math
import rclpy
from rclpy.node import Node

from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from std_msgs.msg import Float32MultiArray

# ── Constants ──────────────────────────────────────────────────────────────────
NUM_SECTORS = 24          # 360° / 24 = 15° per sector
MAX_LIDAR_RANGE = 3.5     # Cap readings beyond this (metres)
WEIGHT_MIN = 0.7          # Weight for minimum reading in a sector
WEIGHT_MEAN = 0.3         # Weight for mean reading in a sector
PUBLISH_HZ = 10.0         # State publish rate


class SensorFusionNode(Node):
    """Fuses LIDAR + odometry into a 27-element state vector."""

    def __init__(self):
        super().__init__('sensor_fusion')

        # ── Internal state ─────────────────────────────────────────────────────
        self._sectors = [MAX_LIDAR_RANGE] * NUM_SECTORS   # 24 LIDAR sectors
        self._x = 0.0
        self._y = 0.0
        self._vx = 0.0
        self._scan_received = False

        # ── Subscribers ────────────────────────────────────────────────────────
        self.create_subscription(
            LaserScan, '/scan', self._scan_callback, 10)
        self.create_subscription(
            Odometry, '/odom', self._odom_callback, 10)

        # ── Publisher ──────────────────────────────────────────────────────────
        self._state_pub = self.create_publisher(
            Float32MultiArray, '/fused_state', 10)

        # ── Timer: publish at ~10 Hz ───────────────────────────────────────────
        self.create_timer(1.0 / PUBLISH_HZ, self._publish_state)

        self.get_logger().info('SensorFusionNode started — publishing /fused_state at 10 Hz')

    # ── Callbacks ──────────────────────────────────────────────────────────────

    def _scan_callback(self, msg: LaserScan):
        """Compress 360 LIDAR readings into 24 sectors."""
        ranges = list(msg.ranges)
        n = len(ranges)

        if n == 0:
            return

        readings_per_sector = n // NUM_SECTORS

        for s in range(NUM_SECTORS):
            start = s * readings_per_sector
            end = start + readings_per_sector if s < NUM_SECTORS - 1 else n
            bucket = ranges[start:end]

            # Sanitise: replace inf/nan with MAX_LIDAR_RANGE
            clean = []
            for r in bucket:
                if math.isfinite(r) and r > 0.0:
                    clean.append(min(r, MAX_LIDAR_RANGE))
                else:
                    clean.append(MAX_LIDAR_RANGE)

            if clean:
                sector_val = WEIGHT_MIN * min(clean) + WEIGHT_MEAN * (sum(clean) / len(clean))
            else:
                sector_val = MAX_LIDAR_RANGE

            self._sectors[s] = round(sector_val, 4)

        self._scan_received = True

    def _odom_callback(self, msg: Odometry):
        """Extract robot position and forward velocity from odometry."""
        self._x = round(msg.pose.pose.position.x, 4)
        self._y = round(msg.pose.pose.position.y, 4)
        self._vx = round(msg.twist.twist.linear.x, 4)

    # ── Publisher ──────────────────────────────────────────────────────────────

    def _publish_state(self):
        """Publish the 27-element fused state vector."""
        if not self._scan_received:
            return   # Wait until we have at least one scan

        state = self._sectors + [self._x, self._y, self._vx]   # 24 + 3 = 27

        msg = Float32MultiArray()
        msg.data = [float(v) for v in state]
        self._state_pub.publish(msg)


# ── Entry Point ────────────────────────────────────────────────────────────────

def main(args=None):
    rclpy.init(args=args)
    node = SensorFusionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
