# Adaptive Hexa-Scorpion

![Python](https://img.shields.io/badge/Python-3.12-blue.svg)
![MuJoCo](https://img.shields.io/badge/MuJoCo-3.2+-green.svg)
![ROS2](https://img.shields.io/badge/ROS2-Humble-orange.svg)
![License](https://img.shields.io/badge/License-MIT-lightgrey.svg)
[![CI](https://github.com/dvcknee/adaptive-hexa-scorpion/actions/workflows/ci.yml/badge.svg)](https://github.com/dvcknee/adaptive-hexa-scorpion/actions/workflows/ci.yml)

![Adaptive Hexa-Scorpion Demo](media/hero_scorpion.gif)

An 8-legged desktop scorpion robot combining fault-tolerant Residual PPO locomotion in MuJoCo, a 4-DOF IK tail manipulator, and a 50 Hz ROS 2 Humble bridge.

## What Works & Known Limits
- **Fault-tolerant walking (`models/scorpion_residual.onnx`):** With 2 diagonal legs locked (`L2, R3`), the ONNX residual policy covers `+0.410 m` with `+0.023 m` lateral drift in 2.5s, compared to `+0.268 m` and `-0.177 m` drift on the CPG baseline (`docs/BENCHMARKS.md`).
- **Known RL scope limit:** The PPO residual is trained for forward walking (`vx_cmd > 0.05`); reverse and in-place turning fall back to the symmetric `TetrapodGait` CPG.
- **Uneven terrain & tabletop patrol:** On an elevated ramp bridge with asymmetric roll bumps (`scene_obstacles.xml`), the CPG baseline tips/falls (`fell=True`), while `onnx_residual` climbs, crosses, and descends upright (`x=+0.536 m`, `min_z=0.056 m`, `fell=False`). `AutonomousBrain` retreats and turns away from tabletop drop-offs using two front claw rangefinders (no rear cliff sensors).
- **Decoupled ROS 2 Humble bridge:** `scorpion_sim_node` (MuJoCo plant) and `scorpion_controller_node` (50 Hz ONNX + CPG) communicate over `/joint_targets`, ready to swap in a physical MCU driver in Phase 2.

## Challenge Showcase

### 1. Locomotion & Autonomy

| 2-Leg Fault Recovery (`L2, R3` locked) | Elevated Bridge & Roll Bumps | Autonomous Tabletop Cliff Patrol |
|---|---|---|
| ![2-leg fault walk](media/fault_2leg.gif) | ![Hard obstacle walk](media/uneven_slats.gif) | ![Autonomous cliff patrol](media/auto_patrol.gif) |

### 2. 4-DOF Tail Manipulation

| 3-Finger Grasp (`50g` cube, `z > 8 cm`) | Side Reach Grasp (`60g` cylinder, `z > 8 cm`) | Rear Electromagnet (steel plate, `z > 6 cm`) |
|---|---|---|
| ![Tail IK grasp](media/tail_ik_grasp.gif) | ![Tail cylinder grasp](media/tail_cylinder_grasp.gif) | ![Tail magnet pickup](media/tail_magnet_pickup.gif) |

## Setup

- **Core (Sim, RL, ONNX):** Windows or Linux, Python 3.12, `uv`, CPU only (no GPU required).
- **ROS 2 Bridge (Optional):** Ubuntu 22.04 (or WSL2 `Ubuntu-22.04`) with ROS 2 Humble (`docs/ros2_wsl2.md`).

```bash
git clone https://github.com/dvcknee/adaptive-hexa-scorpion.git
cd adaptive-hexa-scorpion
uv sync --extra dev
make ros2-build   # Optional: build scorpion_ros2 inside WSL2 Ubuntu-22.04
```

## Quick Start

**Interactive 50 Hz MuJoCo viewer (`W/A/S/D` drive, `B` patrol, `1..8` lock legs):**
```bash
make infer
```

**Unit tests, obstacle/fault benchmarks, and unclipped torque audit:**
```bash
make test
make eval
make torque
```

**Decoupled ROS 2 Humble nodes (`scorpion_sim_node` + `scorpion_controller_node`):**
```bash
make ros2-split
```

**Train or fine-tune Residual PPO (`configs/residual_ppo.toml`):**
```bash
uv run python -m scorpion_sim.train
```

## Documentation & Roadmap
- [System Architecture & ROS 2 Contract](docs/architecture.md) | [RL Formulation & Model Card](docs/rl_experiments.md)
- [Benchmarks & Torque Audit](docs/BENCHMARKS.md) | [ROS 2 Humble WSL2 Guide](docs/ros2_wsl2.md)
- [Phase 2 BOM](hardware/bom.md) | [STM32 Bench Assembly Guide](hardware/assembly_guide.md) | [3D Printable STL Parts](hardware/cad/README.md)
- **Control Spec:** 50 Hz loop, `124`-dim obs -> `16`-dim residual (`±0.25 rad` over CPG), `20`-DOF `/joint_targets` contract between `controller_node` and `sim_node`/`hw_node`.
- **Phase 1 (Done):** MuJoCo physics, Residual PPO (`run_002`), Tail IK, challenge worlds, ONNX 50 Hz, split ROS 2 Humble nodes.
- **Phase 2 (Software & CAD Ready):** BOM & wiring, 50 Hz `47B/27B` UART protocol (`scorpion_hw_node`), `AUTOSAR-inspired` STM32 C99 firmware with `200 ms` watchdog (`hardware/firmware/`), Wokwi simulator (`hardware/wokwi/`), and 5 watertight `.STL` printable parts (`hardware/cad/stl/`); next: physical part printing and bench bring-up.
