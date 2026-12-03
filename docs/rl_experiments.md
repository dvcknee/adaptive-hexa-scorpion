# RL Experiments Log

| Run ID | Config | Scenario | Mean Speed / Drift (2.5s) | Notes |
| :--- | :--- | :--- | :--- | :--- |
| `run_001` | `configs/residual_ppo.toml` (`602,112` steps, 12 CPUs, `21.7 min`) | Normal 8-leg | `0.117 m/s` (`x=0.293m, y=-0.130m`) | Baseline CPG got `x=0.438m, y=+0.020m` |
| `run_001` | `configs/residual_ppo.toml` | 1-leg locked (`L2`) | `0.167 m/s` (`x=0.417m, y=-0.004m`) | 4.7x less lateral drift vs Baseline (`y=+0.019m`) |
| `run_001` | `configs/residual_ppo.toml` | 2-legs locked (`L2, R3`) | `0.142 m/s` (`x=0.355m, y=-0.049m`) | +37% distance and 2.7x less drift vs Baseline (`x=0.259m, y=-0.132m`) |
| `run_002` | Fine-tune `+153k` (`fault_prob=0.35`, `293s`) | Normal 8-leg | `0.132 m/s` (`x=0.330m, y=-0.069m`) | Halved lateral drift vs `run_001` (`-0.130m` -> `-0.069m`) |
| `run_002` | Fine-tune `+153k` (`fault_prob=0.35`) | 2-legs locked (`L2, R3`) | `0.144 m/s` (`x=0.361m, y=+0.055m`) | +39% distance and 2.4x less drift vs Baseline |
