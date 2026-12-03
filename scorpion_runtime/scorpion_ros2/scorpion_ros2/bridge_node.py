"""ROS 2 Humble 50 Hz node wrapping ScorpionBridgeCore."""

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if (_REPO_ROOT / "scorpion_runtime").is_dir() and str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import rclpy  # noqa: E402
from geometry_msgs.msg import Twist  # noqa: E402
from nav_msgs.msg import Odometry  # noqa: E402
from rclpy.node import Node  # noqa: E402
from sensor_msgs.msg import Imu, JointState  # noqa: E402
from std_msgs.msg import Bool, Float32MultiArray, Int32MultiArray  # noqa: E402

from scorpion_runtime.bridge import ScorpionBridgeCore  # noqa: E402


class ScorpionBridgeNode(Node):
    """Publishes 50 Hz MuJoCo + ONNX state and consumes /cmd_vel, /fault_legs, /auto_patrol."""

    def __init__(self) -> None:
        super().__init__("scorpion_bridge")
        self.declare_parameter("onnx_path", "models/scorpion_residual.onnx")
        self.declare_parameter("auto_patrol", False)

        onnx_path = Path(self.get_parameter("onnx_path").get_parameter_value().string_value)
        auto_patrol = bool(self.get_parameter("auto_patrol").get_parameter_value().bool_value)

        self.core = ScorpionBridgeCore(onnx_path=onnx_path)
        self.core.set_auto_mode(auto_patrol)

        self._joint_pub = self.create_publisher(JointState, "joint_states", 10)
        self._imu_pub = self.create_publisher(Imu, "imu/data", 10)
        self._odom_pub = self.create_publisher(Odometry, "odom", 10)
        self._cliff_pub = self.create_publisher(Float32MultiArray, "cliff_sensors", 10)

        self.create_subscription(Twist, "cmd_vel", self._on_cmd_vel, 10)
        self.create_subscription(Int32MultiArray, "fault_legs", self._on_fault_legs, 10)
        self.create_subscription(Bool, "auto_patrol", self._on_auto_patrol, 10)

        self._timer = self.create_timer(self.core.ctrl_dt, self._on_timer)
        self.get_logger().info(
            f"Scorpion ROS 2 bridge started at {1.0 / self.core.ctrl_dt:.0f} Hz (onnx={onnx_path})"
        )

    def _on_cmd_vel(self, msg: Twist) -> None:
        self.core.set_cmd_vel(msg.linear.x, msg.angular.z)

    def _on_fault_legs(self, msg: Int32MultiArray) -> None:
        self.core.set_fault_legs(list(msg.data))

    def _on_auto_patrol(self, msg: Bool) -> None:
        self.core.set_auto_mode(bool(msg.data))

    def _on_timer(self) -> None:
        state = self.core.step()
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
    """Entry point for the scorpion_bridge ROS 2 node."""
    rclpy.init(args=args)
    node = ScorpionBridgeNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
