# RL Experiments & Formulation

## 1. Policy Formulation (`ScorpionResidualEnv`)

- **Control rate:** `50 Hz` (`dt = 0.002 s`, `frame_skip = 10`, `max_episode_steps = 400` / `8.0 s`).
- **Action space (`16` floats in `[-1, 1]`):** residual joint offset added to the CPG prior:
  `targets = clip(cpg_targets + 0.25 * action, joint_limits)`.
- **Observation space (`124` float32):**
  `gyro(3) + proj_grav(3) + cmd(2) + q_leg(16) + 0.1 * dq_leg(16) + q_tail(4) + prev_action(16) + err_history(4 x 16)`.
- **Reward function:**
  `0.5 + 1.5 * exp(-15 * (vx - vx_tgt)^2) + 0.8 * exp(-4 * (wz - wz_tgt)^2) - 1.4 * vy^2 - 2.0 * (gx^2 + gy^2) - w_act * ||a||^2 - 0.05 * ||da||^2`
  where `w_act = 0.015` when legs are locked and `0.05` when all 8 legs are healthy.
- **Domain & fault randomization (`configs/residual_ppo.toml`):**
  table friction `[0.45, 1.25]`, `1-2` locked legs (`fault_prob = 0.35` in `run_002`), random 4-DOF tail pose, `0..1.0 N` palm payload, `vx_cmd in {0.5, 0.8, 1.0}`, `wz_cmd in [-0.5, 0.5]`.

## 2. Pretrained Model Card (`models/scorpion_residual.onnx`)

| Field | Value |
| :--- | :--- |
| Checkpoint | `run_002` (`runs/ppo_scorpion/model.zip` resumed `+150k` -> `755,712` total steps) |
| Policy Network | SB3 PPO `MlpPolicy`, `net_arch = [128, 128]`, CPU (`explained_variance = 0.788`) |
| ONNX I/O | `obs: float32[1, 124]` -> `action: float32[1, 16]` |

## 3. Experiment Log

| Run ID | Config | Scenario | Mean Speed / Drift (2.5s) | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `run_001` | `configs/residual_ppo.toml` (`602,112` steps, 12 CPUs, `21.7 min`) | Normal 8-leg | `0.117 m/s` (`x=0.293m, y=-0.130m`) | Baseline CPG got `x=0.438m, y=+0.020m` |
| `run_001` | `configs/residual_ppo.toml` | 1-leg locked (`L2`) | `0.167 m/s` (`x=0.417m, y=-0.004m`) | 4.7x less lateral drift vs Baseline (`y=+0.019m`) |
| `run_001` | `configs/residual_ppo.toml` | 2-legs locked (`L2, R3`) | `0.142 m/s` (`x=0.355m, y=-0.049m`) | +37% distance and 2.7x less drift vs Baseline (`x=0.259m, y=-0.132m`) |
| `run_002` | Fine-tune `+153k` (`fault_prob=0.35`, `293s`) | Normal 8-leg | `0.132 m/s` (`x=0.330m, y=-0.069m`) | Halved lateral drift vs `run_001` (`-0.130m` -> `-0.069m`) |
| `run_002` | Fine-tune `+153k` (`fault_prob=0.35`) | 2-legs locked (`L2, R3`) | `0.144 m/s` (`x=0.361m, y=+0.055m`) | +39% distance and 2.4x less drift vs Baseline |
