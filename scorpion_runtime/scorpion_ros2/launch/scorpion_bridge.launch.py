"""Launch file for the 50 Hz Adaptive Hexa-Scorpion ROS 2 bridge."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    """Create launch description for scorpion_bridge."""
    return LaunchDescription(
        [
            DeclareLaunchArgument("onnx_path", default_value="models/scorpion_residual.onnx"),
            DeclareLaunchArgument("auto_patrol", default_value="false"),
            Node(
                package="scorpion_ros2",
                executable="scorpion_bridge",
                name="scorpion_bridge",
                output="screen",
                parameters=[
                    {
                        "onnx_path": LaunchConfiguration("onnx_path"),
                        "auto_patrol": LaunchConfiguration("auto_patrol"),
                    }
                ],
            ),
        ]
    )
