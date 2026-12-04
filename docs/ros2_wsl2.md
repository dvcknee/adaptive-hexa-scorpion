# ROS 2 Humble Setup on WSL2 (Ubuntu-22.04)

Run the 50 Hz MuJoCo + ONNX bridge inside WSL2 `Ubuntu-22.04` while keeping the repository on Windows (`D:\Scorpion` -> `/mnt/d/Scorpion`).

## 1. Install ROS 2 Humble (`ros-base`) in Ubuntu-22.04

```bash
sudo apt update && sudo apt install -y software-properties-common curl
sudo add-apt-repository -y universe
sudo curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key -o /usr/share/keyrings/ros-archive-keyring.gpg
echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu $(. /etc/os-release && echo $UBUNTU_CODENAME) main" | sudo tee /etc/apt/sources.list.d/ros2.list > /dev/null
sudo apt update && sudo apt install -y ros-humble-ros-base python3-colcon-common-extensions python3-pip
pip3 install mujoco numpy onnxruntime
```

## 2. Build and Launch `scorpion_ros2`

```bash
source /opt/ros/humble/setup.bash
mkdir -p ~/scorpion_ws/src
ln -sfn /mnt/d/Scorpion/scorpion_runtime/scorpion_ros2 ~/scorpion_ws/src/scorpion_ros2
cd ~/scorpion_ws && colcon build --symlink-install
source ~/scorpion_ws/install/setup.bash
cd /mnt/d/Scorpion
ros2 launch scorpion_ros2 scorpion_bridge.launch.py
# Or run decoupled sim plant + controller nodes over /joint_targets:
ros2 launch scorpion_ros2 scorpion_split.launch.py
```

## 3. Topics

- **Subscribed:** `/cmd_vel` (`geometry_msgs/Twist`), `/fault_legs` (`std_msgs/Int32MultiArray`), `/auto_patrol` (`std_msgs/Bool`)
- **Published (50 Hz):** `/joint_states` (`sensor_msgs/JointState`), `/imu/data` (`sensor_msgs/Imu`), `/odom` (`nav_msgs/Odometry`), `/cliff_sensors` (`std_msgs/Float32MultiArray`)
