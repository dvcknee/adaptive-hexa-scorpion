# Adaptive Hexa-Scorpion

An 8-legged desktop scorpion robot (25-30 cm) combining fault-tolerant RL locomotion in MuJoCo with a 4-DOF inverse-kinematics tail manipulator.

## Core Modules
- **Physics Model (`scorpion_sim/xmls/`):** 8x2-DOF legs, sculpted front sensor pincers, and a 4-DOF tail gripper (21 actuators). [Phase 1 - In Progress]
- **RL & Kinematics (`scorpion_sim/env/`):** Residual PPO locomotion policy with fault randomization and tail IK solver. [Phase 1 - Planned]
- **ONNX Inference (`scorpion_sim/`):** 50 Hz standalone MuJoCo verification and peak joint torque logging. [Phase 1 - Planned]
- **Hardware & Runtime (`scorpion_runtime/`, `hardware/`):** ROS 2 Humble bridge, 3D-printed chassis, and STM32/ESP32 controller. [Phase 2 - Planned]

## Tech Stack & Quickstart
- **Stack:** Python 3.12, `uv`, MuJoCo (CPU), Gymnasium, Stable-Baselines3, ONNX Runtime.

```bash
git clone https://github.com/dvcknee/adaptive-hexa-scorpion.git
cd adaptive-hexa-scorpion
uv sync --extra dev
uv run pytest
```

## Documentation
- [System Architecture](docs/architecture.md)
- [RL Experiments Log](docs/rl_experiments.md)

## Note
Phase 1 validates kinematics, fault-tolerant locomotion, and peak joint torque in MuJoCo before selecting physical actuators for Phase 2.
