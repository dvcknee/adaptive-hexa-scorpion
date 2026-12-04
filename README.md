# Adaptive Hexa-Scorpion

![Python](https://img.shields.io/badge/Python-3.12-blue.svg)
![MuJoCo](https://img.shields.io/badge/MuJoCo-3.2+-green.svg)
![ROS2](https://img.shields.io/badge/ROS2-Humble-orange.svg)
![License](https://img.shields.io/badge/License-MIT-lightgrey.svg)

An 8-legged desktop scorpion robot (25-30 cm) combining fault-tolerant Residual PPO locomotion in MuJoCo, a 4-DOF IK tail manipulator, and a 50 Hz ROS 2 Humble bridge.

## What Works & Known Limits
- **Fault-tolerant walking (`models/scorpion_residual.onnx`):** With 2 diagonal legs locked (`L2, R3`), the ONNX residual policy covers `+0.410 m` with `+0.023 m` lateral drift in 2.5s, compared to `+0.268 m` and `-0.177 m` drift on the CPG baseline (`docs/BENCHMARKS.md`).
- **Known RL scope limit:** The PPO residual is trained for forward walking (`vx_cmd > 0.05`); reverse and in-place turning fall back to the symmetric `TetrapodGait` CPG.
- **Uneven micro-terrain & tabletop patrol:** Clears 5-10 mm desktop slats (`scene_obstacles.xml`) without falling, and `AutonomousBrain` retreats and turns away from tabletop drop-offs using two front claw rangefinders (no rear cliff sensors).
- **Decoupled ROS 2 Humble bridge:** `scorpion_sim_node` (MuJoCo plant) and `scorpion_controller_node` (50 Hz ONNX + CPG) communicate over `/joint_targets`, ready to swap in a physical MCU driver in Phase 2.

## Challenge Showcase

### 1. Locomotion & Autonomy

| 2-Leg Fault Recovery (`L2, R3` locked) | Uneven Slats (`5-10 mm`, `scene_obstacles.xml`) | Autonomous Tabletop Cliff Patrol |
|---|---|---|
| ![2-leg fault walk](media/fault_2leg.gif) | ![Uneven slats walk](media/uneven_slats.gif) | ![Autonomous cliff patrol](media/auto_patrol.gif) |

### 2. 4-DOF Tail Manipulation

| 3-Finger Fin-Ray Grasp (`50g` cube, `z > 8 cm`) | Rear Electromagnet Pickup (steel plate, `z > 6 cm`) |
|---|---|
| ![Tail IK grasp](media/tail_ik_grasp.gif) | ![Tail magnet pickup](media/tail_magnet_pickup.gif) |

## Quickstart

```bash
git clone https://github.com/dvcknee/adaptive-hexa-scorpion.git
cd adaptive-hexa-scorpion
uv sync --extra dev
make test       # 22 unit tests (MuJoCo, IK, ONNX, ROS 2 core)
make infer      # Interactive 50 Hz viewer (W/A/S/D, B patrol, 1..8 leg faults)
make eval       # Re-run benchmarks -> docs/data/locomotion_eval.csv
make torque     # Unclipped Peak & RMS torque audit for Phase 2 servo sizing
```

## Documentation & Roadmap
- [Benchmarks & Torque Audit](docs/BENCHMARKS.md) | [RL Experiments Log](docs/rl_experiments.md)
- [System Architecture](docs/architecture.md) | [ROS 2 Humble WSL2 Guide](docs/ros2_wsl2.md)
- **Phase 1 (Done):** MuJoCo physics, Residual PPO (`run_002`), Tail IK, challenge worlds, ONNX 50 Hz, split ROS 2 Humble nodes.
- **Phase 2 (Next):** Hardware BOM from RMS torque (`>=10-15 kg.cm` servos), STM32/ESP32 UART driver replacing `scorpion_sim_node`, and 3D-printed chassis.
