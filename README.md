# Adaptive Hexa-Scorpion

An 8-legged desktop scorpion robot (25-30 cm) combining fault-tolerant Residual PPO locomotion in MuJoCo with a 4-DOF inverse-kinematics tail manipulator and a 50 Hz ROS 2 Humble bridge.

![Adaptive Hexa-Scorpion Demo](media/hero_scorpion.gif)

## Core Modules
- **Physics Model (`scorpion_sim/xmls/`):** 8x2-DOF legs, sculpted front sensor pincers, and a 4-DOF tail gripper (21 actuators).
- **RL & Kinematics (`scorpion_sim/env/`):** Tetrapod CPG + Residual PPO policy (`models/scorpion_residual.onnx`) with 1-2 leg lock tolerance, damped least-squares tail IK, and autonomous tabletop cliff patrol.
- **ONNX Inference (`scorpion_sim/`):** 50 Hz standalone MuJoCo viewer (`mujoco_infer.py`), peak actuator torque logging, and offscreen demo renderer.
- **ROS 2 Bridge (`scorpion_runtime/`):** Decoupled 50 Hz `ScorpionBridgeCore` and `scorpion_ros2` Humble package (`/cmd_vel`, `/fault_legs`, `/joint_states`, `/imu/data`, `/odom`).

## Tech Stack & Quickstart
- **Stack:** Python 3.12, `uv`, MuJoCo (CPU), Gymnasium, Stable-Baselines3, ONNX Runtime, ROS 2 Humble (WSL2).

```bash
git clone https://github.com/dvcknee/adaptive-hexa-scorpion.git
cd adaptive-hexa-scorpion
uv sync --extra dev
uv run pytest
uv run python -m scorpion_sim.mujoco_infer
```

## Documentation
- [System Architecture](docs/architecture.md)
- [RL Experiments Log](docs/rl_experiments.md)
- [ROS 2 Humble WSL2 Guide](docs/ros2_wsl2.md)

## Note
Phase 1 validates kinematics, fault-tolerant locomotion, and peak joint torque in MuJoCo before selecting physical actuators for Phase 2.
