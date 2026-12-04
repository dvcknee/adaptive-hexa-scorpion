# System Architecture

## Target Morphology (25-30 cm Desktop Scale)
- **Locomotion:** 8 legs x 2 DOF (16 joints: hip yaw + femur pitch). *(The repository retains its initial `adaptive-hexa-scorpion` name; the chassis was expanded from 6 to 8 legs to preserve static stability under 1-2 leg lock faults.)*
- **Front Pincers:** 2 fixed sculpted sensor mounts carrying downward cliff sensors (`cliff_left`, `cliff_right`) and a front camera (`front_cam`).
- **Tail Manipulator:** 4-DOF arm (1 base yaw + 3 pitch links) + 1 tendon-driven 3-finger gripper + electromagnet for 30-100g objects.

## Layered Control Pipeline
1. **Physics & Sensors (`scorpion_sim/xmls/`):** MuJoCo MJCF model (`21` actuators, `5` sensors) with servo torque/damping limits.
2. **Residual RL Locomotion (`scorpion_sim/env/`):** Tetrapod CPG baseline combined with a PPO residual policy conditioned on tail joint angles and a 4-step tracking-error history buffer.
3. **Tail Inverse Kinematics (`scorpion_sim/env/`):** Damped Least Squares Jacobian IK (`mj_jacSite`) with joint-limit clamping.
4. **ONNX Verification (`scorpion_sim/`):** Standalone 50 Hz inference loop in MuJoCo for fault-injection testing and unclipped peak/RMS torque extraction.
5. **ROS 2 & Hardware Bridge (`scorpion_runtime/`, `hardware/`):** Decoupled 50 Hz `scorpion_controller_node` and `scorpion_sim_node` over `/joint_targets` (ready to swap `scorpion_sim_node` for an STM32/ESP32 driver in Phase 2).

## Actuator & Sensor Contract (`scorpion.xml`)

| Group | Count | Joint / Signal Range | XML `forcerange` |
| :--- | :--- | :--- | :--- |
| Leg Hip Yaw | 8 | `[-0.55, +0.55] rad` | `[-0.35, +0.35] Nm` |
| Leg Femur Pitch | 8 | `[-1.10, +0.95] rad` | `[-0.35, +0.35] Nm` |
| Tail Base (`yaw`, `pitch_1`) | 2 | `[-3.14, +3.14]`, `[-0.45, +1.95] rad` | `[-1.20, +1.20] Nm` |
| Tail Distal (`pitch_2`, `pitch_3`) | 2 | `[-0.30, +2.05]`, `[-1.20, +1.85] rad` | `[-0.35, +0.35] Nm` |
| Gripper Tendon | 1 | `[-1.95, +2.40]` | `[-5.0, +5.0] N` |
| Sensors | 5 | `imu_quat`, `imu_gyro`, `imu_acc`, `cliff_left`, `cliff_right` | Rangefinder + IMU |

## ROS 2 Humble Topic Interface (`50 Hz`)

| Topic | Type | Publisher -> Subscriber | Purpose |
| :--- | :--- | :--- | :--- |
| `/cmd_vel` | `geometry_msgs/Twist` | Teleop/Nav -> `controller_node` | Forward (`linear.x`) & yaw (`angular.z`) command |
| `/fault_legs` | `std_msgs/Int32MultiArray` | Test/CLI -> `controller_node` | Active locked-leg indices `[0..7]` |
| `/auto_patrol` | `std_msgs/Bool` | Test/CLI -> `controller_node` | Toggle `AutonomousBrain` cliff patrol |
| `/joint_targets` | `std_msgs/Float64MultiArray` | `controller_node` -> `sim_node` | 20-DOF target angles (`16` legs + `4` tail) |
| `/joint_states` | `sensor_msgs/JointState` | `sim_node` -> `controller_node` | 20-DOF joint positions & velocities |
| `/imu/data` | `sensor_msgs/Imu` | `sim_node` -> `controller_node` | Torso orientation quaternion & angular velocity |
| `/cliff_sensors` | `std_msgs/Float32MultiArray` | `sim_node` -> `controller_node` | Front `[cliff_left_m, cliff_right_m]` distances |
| `/odom` | `nav_msgs/Odometry` | `sim_node` -> `controller_node` | Torso pose for stall/patrol supervision |

## Repository Structure

```text
scorpion_sim/       # MuJoCo MJCF scenes, CPG, Residual PPO, Tail IK, ONNX inference, benchmarks
scorpion_runtime/   # Decoupled 50 Hz ROS 2 Humble nodes (scorpion_sim_node & scorpion_controller_node)
models/             # Pretrained ONNX policy (scorpion_residual.onnx)
configs/            # PPO & domain randomization configs (residual_ppo.toml)
docs/               # Benchmarks, RL logs, architecture, and WSL2 ROS 2 guide
tests/              # Unit & physics verification suite (pytest)
hardware/           # Phase 2 BOM, wiring, and CAD (upcoming)
```
