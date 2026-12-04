"""ROS 2 Humble 50 Hz ONNX + CPG controller node (hardware-agnostic)."""

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if (_REPO_ROOT / "scorpion_runtime").is_dir() and str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Bool, Float32MultiArray, Float64MultiArray, Int32MultiArray

from scorpion_runtime.bridge import ScorpionControllerCore


class ScorpionControllerNode(Node):
    """Consumes sensor topics and publishes 20-DOF /joint_targets at 50 Hz."""

    def __init__(self) -> None:
        super().__init__("scorpion_controller_node")
        self.declare_parameter("onnx_path", "models/scorpion_residual.onnx")
        self.declare_parameter("auto_patrol", False)

        onnx_path = Path(self.get_parameter("onnx_path").get_parameter_value().string_value)
        auto_patrol = bool(self.get_parameter("auto_patrol").get_parameter_value().bool_value)

        self.ctrl = ScorpionControllerCore(onnx_path=onnx_path)
        self.ctrl.set_auto_mode(auto_patrol)

        self._q = [0.0] * 20
        self._dq = [0.0] * 20
        self._quat = [1.0, 0.0, 0.0, 0.0]
        self._gyro = [0.0, 0.0, 0.0]
        self._cl = 0.05
        self._cr = 0.05
        self._xy: tuple[float, float] | None = None

        self._target_pub = self.create_publisher(Float64MultiArray, "joint_targets", 10)
        self.create_subscription(Twist, "cmd_vel", self._on_cmd_vel, 10)
        self.create_subscription(Int32MultiArray, "fault_legs", self._on_fault_legs, 10)
        self.create_subscription(Bool, "auto_patrol", self._on_auto_patrol, 10)
        self.create_subscription(JointState, "joint_states", self._on_joint_states, 10)
        self.create_subscription(Imu, "imu/data", self._on_imu, 10)
        self.create_subscription(Float32MultiArray, "cliff_sensors", self._on_cliffs, 10)
        self.create_subscription(Odometry, "odom", self._on_odom, 10)

        self._timer = self.create_timer(self.ctrl.ctrl_dt, self._on_timer)
        self.get_logger().info(f"Scorpion controller node started at 50 Hz (onnx={onnx_path})")

    def _on_cmd_vel(self, msg: Twist) -> None:
        self.ctrl.set_cmd_vel(msg.linear.x, msg.angular.z)

    def _on_fault_legs(self, msg: Int32MultiArray) -> None:
        self.ctrl.set_fault_legs(list(msg.data))

    def _on_auto_patrol(self, msg: Bool) -> None:
        self.ctrl.set_auto_mode(bool(msg.data))

    def _on_joint_states(self, msg: JointState) -> None:
        if len(msg.position) >= 20:
            self._q = list(msg.position[:20])
        if len(msg.velocity) >= 20:
            self._dq = list(msg.velocity[:20])

    def _on_imu(self, msg: Imu) -> None:
        self._quat = [
            msg.orientation.w,
            msg.orientation.x,
            msg.orientation.y,
            msg.orientation.z,
        ]
        self._gyro = [
            msg.angular_velocity.x,
            msg.angular_velocity.y,
            msg.angular_velocity.z,
        ]

    def _on_cliffs(self, msg: Float32MultiArray) -> None:
        if len(msg.data) >= 2:
            self._cl = float(msg.data[0])
            self._cr = float(msg.data[1])

    def _on_odom(self, msg: Odometry) -> None:
        self._xy = (float(msg.pose.pose.position.x), float(msg.pose.pose.position.y))

    def _on_timer(self) -> None:
        targets = self.ctrl.compute_targets(
            self._q,
            self._dq,
            self._quat,
            self._gyro,
            self._cl,
            self._cr,
            torso_xy=self._xy,
        )
        out = Float64MultiArray()
        out.data = targets
        self._target_pub.publish(out)


def main(args: list[str] | None = None) -> None:
    """Entry point for scorpion_controller_node."""
    rclpy.init(args=args)
    node = ScorpionControllerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
