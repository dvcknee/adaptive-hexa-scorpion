# Benchmarks

All locomotion numbers below are generated deterministically by `uv run python -m scorpion_sim.eval_benchmark` and stored in [locomotion_eval.csv](data/locomotion_eval.csv).

## 1. Locomotion & Challenge Worlds

| Scenario | Controller | Duration | `x` (m) | `y` drift (m) | `min_z` (m) | Fell |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Flat 8-leg (`scene_tabletop.xml`) | `cpg_baseline` | 2.5s | +0.441 | +0.004 | 0.053 | False |
| Flat 8-leg (`scene_tabletop.xml`) | `onnx_residual` | 2.5s | +0.329 | -0.001 | 0.056 | False |
| 1-leg locked `L2` | `cpg_baseline` | 2.5s | +0.455 | +0.003 | 0.053 | False |
| 1-leg locked `L2` | `onnx_residual` | 2.5s | +0.344 | +0.004 | 0.056 | False |
| 2-leg locked `L2, R3` | `cpg_baseline` | 2.5s | +0.268 | -0.177 | 0.053 | False |
| 2-leg locked `L2, R3` | `onnx_residual` | 2.5s | +0.410 | +0.023 | 0.056 | False |
| Uneven 15-18mm roll bumps + 22mm steps (`scene_obstacles.xml`) | `cpg_baseline` | 5.0s | +1.024 | +0.083 | -3.402 | True |
| Uneven 15-18mm roll bumps + 22mm steps (`scene_obstacles.xml`) | `onnx_residual` | 5.0s | +0.418 | -0.181 | 0.056 | False |
| Tabletop edge patrol (`x0=0.30m`, 2 retreats) | `autonomous_brain_onnx` | 12.0s | +0.331 | +0.284 | 0.054 | False |

## 2. Unclipped Actuator Torque Audit (Phase 2 Sizing)

Measured via `uv run python -m scorpion_sim.torque_audit` with actuator `forcerange` limits widened in memory (excluding the first 0.10s spawn transient):

| Scenario | Joint Group | Steady Peak | RMS (Continuous) |
| :--- | :--- | :--- | :--- |
| Normal 8-leg walk | `Leg Hip Yaw` | 2.500 Nm (25.49 kg.cm) | 0.379 Nm (3.87 kg.cm) |
| Normal 8-leg walk | `Leg Femur Pitch` | 2.500 Nm (25.49 kg.cm) | 0.517 Nm (5.27 kg.cm) |
| 2-leg locked (`L2, R3`) | `Leg Hip Yaw` | 2.500 Nm (25.49 kg.cm) | 0.632 Nm (6.44 kg.cm) |
| 2-leg locked (`L2, R3`) | `Leg Femur Pitch` | 2.500 Nm (25.49 kg.cm) | 0.657 Nm (6.70 kg.cm) |
| Walk + Tail reach + 100g | `Tail Base (0-1)` | 0.641 Nm (6.53 kg.cm) | 0.248 Nm (2.52 kg.cm) |
| Walk + Tail reach + 100g | `Tail Distal (2-3)` | 0.446 Nm (4.55 kg.cm) | 0.156 Nm (1.59 kg.cm) |
| Walk + Tail reach + 100g | `Gripper Tendon` | 3.003 N | 2.773 N |
