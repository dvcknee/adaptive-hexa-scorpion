"""ROS 2 Humble 50 Hz hardware UART driver node (replaces scorpion_sim_node in Phase 2)."""

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if (_REPO_ROOT / "scorpion_runtime").is_dir() and str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Float32MultiArray, Float64MultiArray

from scorpion_runtime.serial_protocol import MockSerialTransport, ScorpionHardwareCore


class ScorpionHardwareNode(Node):
    """Bridges /joint_targets to MCU UART at 50 Hz (falls back to MockSerialTransport if sim)."""

    def __init__(self) -> None:
        super().__init__("scorpion_hw_node")
        self.declare_parameter("port", "mock")
        self.declare_parameter("baudrate", 921600)

        port = self.get_parameter("port").get_parameter_value().string_value
        baudrate = int(self.get_parameter("baudrate").get_parameter_value().integer_value)

        if port == "mock":
            transport = MockSerialTransport()
        else:
            import serial  # type: ignore[import-untyped]

            transport = serial.Serial(port, baudrate=baudrate, timeout=0.015)

        self.hw = ScorpionHardwareCore(transport=transport)
        self._joint_pub = self.create_publisher(JointState, "joint_states", 10)
        self._imu_pub = self.create_publisher(Imu, "imu/data", 10)
        self._cliff_pub = self.create_publisher(Float32MultiArray, "cliff_sensors", 10)
        self.create_subscription(Float64MultiArray, "joint_targets", self._on_targets, 10)

        self._timer = self.create_timer(self.hw.ctrl_dt, self._on_timer)
        self.get_logger().info(f"Scorpion HW node started at 50 Hz (port={port}, baud={baudrate})")

    def _on_targets(self, msg: Float64MultiArray) -> None:
        self.hw.set_joint_targets(list(msg.data))

    def _on_timer(self) -> None:
        state = self.hw.step()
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

        cliff = Float32MultiArray()
        cliff.data = [state.cliff_left_m, state.cliff_right_m]
        self._cliff_pub.publish(cliff)


def main(args: list[str] | None = None) -> None:
    """Entry point for scorpion_hw_node."""
    rclpy.init(args=args)
    node = ScorpionHardwareNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
