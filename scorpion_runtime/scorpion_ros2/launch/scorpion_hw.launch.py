"""Phase 2 launch file: physical MCU UART driver + 50 Hz ONNX controller."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    """Launch scorpion_hw_node and scorpion_controller_node together."""
    return LaunchDescription(
        [
            DeclareLaunchArgument("port", default_value="mock"),
            DeclareLaunchArgument("baudrate", default_value="921600"),
            DeclareLaunchArgument("onnx_path", default_value="models/scorpion_residual.onnx"),
            Node(
                package="scorpion_ros2",
                executable="scorpion_hw_node",
                name="scorpion_hw_node",
                output="screen",
                parameters=[
                    {
                        "port": LaunchConfiguration("port"),
                        "baudrate": LaunchConfiguration("baudrate"),
                    }
                ],
            ),
            Node(
                package="scorpion_ros2",
                executable="scorpion_controller_node",
                name="scorpion_controller_node",
                output="screen",
                parameters=[{"onnx_path": LaunchConfiguration("onnx_path")}],
            ),
        ]
    )
