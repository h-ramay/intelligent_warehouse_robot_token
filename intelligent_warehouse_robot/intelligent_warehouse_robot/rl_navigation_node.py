"""
RL Navigation Node — intelligent_warehouse_robot
Leeds Beckett University | Intelligent Systems & Robotics (Level 7)

Purpose:
    Q-Learning controller for autonomous warehouse navigation.
    Learns to avoid obstacles and navigate open space using
    ε-greedy exploration and the Bellman equation.

Algorithm : Model-free Q-Learning (tabular)
State     : 24 discretised LIDAR sectors (3 buckets each)
Actions   : 5 (Forward, Left, Right, Slow, Stop)
Reward    : Distance-based shaped reward

Topics:
    Subscribers : /fused_state (std_msgs/msg/Float32MultiArray)
    Publishers  : /cmd_vel    (geometry_msgs/msg/TwistStamped)
"""

import os
import pickle
import random
import math

import rclpy
from rclpy.node import Node

from std_msgs.msg import Float32MultiArray
from geometry_msgs.msg import TwistStamped

# ── Q-Learning Hyper-parameters ───────────────────────────────────────────────
ALPHA   = 0.1     # Learning rate
GAMMA   = 0.99    # Discount factor
EPSILON_START = 0.3   # Initial exploration rate
EPSILON_MIN   = 0.01  # Minimum exploration rate
EPSILON_DECAY = 0.9995

# ── Distance Thresholds (metres) ───────────────────────────────────────────────
MIN_SAFE_DIST    = 0.40   # Danger — collision zone
WALL_AHEAD_DIST  = 0.55   # Wall detection — trigger escape
WARN_DIST        = 0.80   # Approaching wall
NEAR_DIST        = 0.60   # Near obstacle

# ── Action Space ──────────────────────────────────────────────────────────────
# (linear m/s, angular rad/s)
ACTIONS = {
    0: (0.10, 0.0),    # Forward
    1: (0.0,  0.5),    # Turn Left
    2: (0.0, -0.5),    # Turn Right
    3: (0.02, 0.0),    # Slow Forward
    4: (0.0,  0.0),    # Stop
}
NUM_ACTIONS = len(ACTIONS)

# ── State Discretisation ──────────────────────────────────────────────────────
NUM_SECTORS  = 24
NUM_BUCKETS  = 3   # 0 = danger (<0.4), 1 = warning (<0.8), 2 = clear (>=0.8)

# ── Misc ──────────────────────────────────────────────────────────────────────
Q_TABLE_PATH  = '/tmp/q_table.pkl'
SAVE_INTERVAL = 200    # Save Q-table every N steps
LOG_INTERVAL  = 100    # Log progress every N steps
STUCK_LIMIT   = 5      # Aggressive spin after N stuck steps


def _discretise_sector(dist: float) -> int:
    """Map a distance value to a bucket: 0=danger, 1=warning, 2=clear."""
    if dist < MIN_SAFE_DIST:
        return 0
    elif dist < WARN_DIST:
        return 1
    else:
        return 2


def _state_key(sectors: list) -> tuple:
    """Convert sector distances into a discrete hashable state key."""
    return tuple(_discretise_sector(d) for d in sectors[:NUM_SECTORS])


class RLNavigationNode(Node):
    """Q-Learning obstacle avoidance and navigation controller."""

    def __init__(self):
        super().__init__('rl_navigator')

        # ── Q-Table ───────────────────────────────────────────────────────────
        self._q_table: dict = {}
        self._load_q_table()

        # ── RL State ──────────────────────────────────────────────────────────
        self._epsilon = EPSILON_START
        self._prev_state_key = None
        self._prev_action = None
        self._step_count = 0
        self._reward_history = []

        # ── Wall escape bookkeeping ────────────────────────────────────────────
        self._stuck_counter = 0

        # ── Latest sensor data ────────────────────────────────────────────────
        self._sectors = [3.5] * NUM_SECTORS
        self._vx = 0.0

        # ── Subscriber ────────────────────────────────────────────────────────
        self.create_subscription(
            Float32MultiArray, '/fused_state', self._state_callback, 10)

        # ── Publisher ─────────────────────────────────────────────────────────
        self._cmd_pub = self.create_publisher(TwistStamped, '/cmd_vel', 10)

        self.get_logger().info('RLNavigationNode started — Q-Learning active')

    # ── Q-Table Persistence ───────────────────────────────────────────────────

    def _load_q_table(self):
        if os.path.exists(Q_TABLE_PATH):
            try:
                with open(Q_TABLE_PATH, 'rb') as f:
                    self._q_table = pickle.load(f)
                self.get_logger().info(
                    f'Q-table loaded from {Q_TABLE_PATH} '
                    f'({len(self._q_table)} states)')
            except Exception as e:
                self.get_logger().warn(f'Could not load Q-table: {e}')
                self._q_table = {}
        else:
            self.get_logger().info('No saved Q-table — starting fresh')

    def _save_q_table(self):
        try:
            with open(Q_TABLE_PATH, 'wb') as f:
                pickle.dump(self._q_table, f)
        except Exception as e:
            self.get_logger().warn(f'Could not save Q-table: {e}')

    # ── Q-Table Access ────────────────────────────────────────────────────────

    def _get_q_values(self, state_key: tuple) -> list:
        if state_key not in self._q_table:
            self._q_table[state_key] = [0.0] * NUM_ACTIONS
        return self._q_table[state_key]

    def _select_action(self, state_key: tuple) -> int:
        """ε-greedy action selection."""
        if random.random() < self._epsilon:
            return random.randint(0, NUM_ACTIONS - 1)
        q_vals = self._get_q_values(state_key)
        return q_vals.index(max(q_vals))

    def _update_q_table(self, s, a, r, s_next):
        """Bellman equation: Q(s,a) ← Q(s,a) + α*(r + γ*max Q(s') - Q(s,a))"""
        q_sa = self._get_q_values(s)[a]
        max_q_next = max(self._get_q_values(s_next))
        td_error = r + GAMMA * max_q_next - q_sa
        self._q_table[s][a] = q_sa + ALPHA * td_error

    # ── Reward Shaping ────────────────────────────────────────────────────────

    def _compute_reward(self, sectors: list, vx: float) -> float:
        """Compute shaped reward based on distances."""
        min_dist   = min(sectors)
        front_dist = sectors[0]   # Sector 0 faces directly forward

        if min_dist < MIN_SAFE_DIST:
            return -150.0
        elif front_dist < WALL_AHEAD_DIST:
            return -80.0
        elif front_dist < WARN_DIST:
            return -20.0
        elif min_dist < NEAR_DIST:
            return -5.0
        else:
            return 1.0 + (vx * 2.0)

    # ── Wall Escape Override ──────────────────────────────────────────────────

    def _wall_escape_action(self, sectors: list) -> int | None:
        """
        If a wall is directly ahead, force a turn toward open space.
        Returns an action index or None if no override needed.
        """
        front_dist = sectors[0]

        if front_dist >= WALL_AHEAD_DIST:
            self._stuck_counter = 0
            return None   # No override needed

        # Wall detected ahead — pick the more open side
        left_dist  = sectors[6]    # ~90° left
        right_dist = sectors[18]   # ~90° right (sector 18 ≈ 270° → right)

        self._stuck_counter += 1

        if self._stuck_counter >= STUCK_LIMIT:
            # Stuck — aggressive spin
            return 1   # Turn Left at 0.5 rad/s (we override speed below)

        return 1 if left_dist >= right_dist else 2

    # ── Command Publishing ────────────────────────────────────────────────────

    def _publish_cmd(self, linear: float, angular: float, aggressive: bool = False):
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.twist.linear.x = linear
        msg.twist.angular.z = 0.8 if aggressive else angular
        self._cmd_pub.publish(msg)

    # ── Main Callback ─────────────────────────────────────────────────────────

    def _state_callback(self, msg: Float32MultiArray):
        data = list(msg.data)
        if len(data) < 27:
            return

        self._sectors = data[:NUM_SECTORS]
        self._vx      = data[26]

        state_key = _state_key(self._sectors)

        # ── Wall Escape Override ───────────────────────────────────────────────
        override_action = self._wall_escape_action(self._sectors)
        if override_action is not None:
            aggressive = self._stuck_counter >= STUCK_LIMIT
            lin, ang = ACTIONS[override_action]
            self._publish_cmd(lin, ang, aggressive=aggressive)
        else:
            # ── ε-greedy Q-Learning Action ────────────────────────────────────
            action = self._select_action(state_key)
            lin, ang = ACTIONS[action]
            self._publish_cmd(lin, ang)

        # ── Q-Table Update ────────────────────────────────────────────────────
        reward = self._compute_reward(self._sectors, self._vx)
        self._reward_history.append(reward)

        if self._prev_state_key is not None and self._prev_action is not None:
            self._update_q_table(
                self._prev_state_key,
                self._prev_action,
                reward,
                state_key
            )

        self._prev_state_key = state_key
        self._prev_action = override_action if override_action is not None else \
            self._select_action(state_key)

        # ── Epsilon Decay ─────────────────────────────────────────────────────
        self._epsilon = max(EPSILON_MIN, self._epsilon * EPSILON_DECAY)

        self._step_count += 1

        # ── Logging ───────────────────────────────────────────────────────────
        if self._step_count % LOG_INTERVAL == 0:
            avg_reward = sum(self._reward_history[-LOG_INTERVAL:]) / LOG_INTERVAL
            self.get_logger().info(
                f'Step {self._step_count:5d} | '
                f'ε={self._epsilon:.4f} | '
                f'avg_reward={avg_reward:7.2f} | '
                f'Q-states={len(self._q_table)}'
            )

        # ── Save Q-Table ──────────────────────────────────────────────────────
        if self._step_count % SAVE_INTERVAL == 0:
            self._save_q_table()
            self.get_logger().info(
                f'Q-table saved ({len(self._q_table)} states) → {Q_TABLE_PATH}')


# ── Entry Point ────────────────────────────────────────────────────────────────

def main(args=None):
    rclpy.init(args=args)
    node = RLNavigationNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.get_logger().info('Shutting down — saving Q-table...')
        node._save_q_table()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
