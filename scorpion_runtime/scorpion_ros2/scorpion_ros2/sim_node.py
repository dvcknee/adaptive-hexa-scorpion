"""ROS 2 Humble 50 Hz MuJoCo plant node (consumes /joint_targets, publishes sensors)."""

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if (_REPO_ROOT / "scorpion_runtime").is_dir() and str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Float32MultiArray, Float64MultiArray

from scorpion_runtime.bridge import ScorpionPlantCore


class ScorpionSimNode(Node):
    """MuJoCo physics plant node decoupled from policy/controller."""

    def __init__(self) -> None:
        super().__init__("scorpion_sim_node")
        self.plant = ScorpionPlantCore()

        self._joint_pub = self.create_publisher(JointState, "joint_states", 10)
        self._imu_pub = self.create_publisher(Imu, "imu/data", 10)
        self._odom_pub = self.create_publisher(Odometry, "odom", 10)
        self._cliff_pub = self.create_publisher(Float32MultiArray, "cliff_sensors", 10)

        self.create_subscription(Float64MultiArray, "joint_targets", self._on_targets, 10)
        self._timer = self.create_timer(self.plant.ctrl_dt, self._on_timer)
        self.get_logger().info("Scorpion MuJoCo sim plant node started at 50 Hz")

    def _on_targets(self, msg: Float64MultiArray) -> None:
        self.plant.set_joint_targets(list(msg.data))

    def _on_timer(self) -> None:
        state = self.plant.step()
        stamp = self.get_clock().now().to_msg()

        js = JointState()
        js.header.stamp = stamp
        js.name = state.joint_names
        js.position = state.joint_positions
        js.velocity = state.joint_velocities
        self._joint_pub.publish(js)

        imu = Imu()
        imu.header.stamp = stamp
        imu.header.frame_id = "torso"
        imu.orientation.w = state.imu_quat_wxyz[0]
        imu.orientation.x = state.imu_quat_wxyz[1]
        imu.orientation.y = state.imu_quat_wxyz[2]
        imu.orientation.z = state.imu_quat_wxyz[3]
        imu.angular_velocity.x = state.imu_gyro_xyz[0]
        imu.angular_velocity.y = state.imu_gyro_xyz[1]
        imu.angular_velocity.z = state.imu_gyro_xyz[2]
        self._imu_pub.publish(imu)

        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = "odom"
        odom.child_frame_id = "torso"
        odom.pose.pose.position.x = state.torso_pos_xyz[0]
        odom.pose.pose.position.y = state.torso_pos_xyz[1]
        odom.pose.pose.position.z = state.torso_pos_xyz[2]
        odom.pose.pose.orientation = imu.orientation
        self._odom_pub.publish(odom)

        cliff = Float32MultiArray()
        cliff.data = [state.cliff_left_m, state.cliff_right_m]
        self._cliff_pub.publish(cliff)


def main(args: list[str] | None = None) -> None:
    """Entry point for scorpion_sim_node."""
    rclpy.init(args=args)
    node = ScorpionSimNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
