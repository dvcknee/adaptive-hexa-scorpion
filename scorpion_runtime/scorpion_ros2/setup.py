from glob import glob

from setuptools import find_packages, setup

package_name = "scorpion_ros2"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="dvcknee",
    maintainer_email="dvcknee@users.noreply.github.com",
    description="ROS 2 Humble 50 Hz MuJoCo + ONNX bridge for Adaptive Hexa-Scorpion.",
    license="MIT",
    entry_points={
        "console_scripts": [
            "scorpion_bridge = scorpion_ros2.bridge_node:main",
            "scorpion_sim_node = scorpion_ros2.sim_node:main",
            "scorpion_hw_node = scorpion_ros2.hw_node:main",
            "scorpion_controller_node = scorpion_ros2.controller_node:main",
        ],
    },
)
