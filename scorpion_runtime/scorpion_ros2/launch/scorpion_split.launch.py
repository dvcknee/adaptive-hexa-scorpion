"""Split launch file: decoupled MuJoCo plant + ONNX controller over /joint_targets."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    """Launch scorpion_sim_node and scorpion_controller_node together."""
    return LaunchDescription(
        [
            DeclareLaunchArgument("onnx_path", default_value="models/scorpion_residual.onnx"),
            DeclareLaunchArgument("auto_patrol", default_value="false"),
            Node(
                package="scorpion_ros2",
                executable="scorpion_sim_node",
                name="scorpion_sim_node",
                output="screen",
            ),
            Node(
                package="scorpion_ros2",
                executable="scorpion_controller_node",
                name="scorpion_controller_node",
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
