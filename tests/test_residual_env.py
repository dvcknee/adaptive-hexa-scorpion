"""Unit and smoke tests for Residual RL environment, training, and ONNX export."""

from pathlib import Path

import numpy as np
from gymnasium.utils.env_checker import check_env

from scorpion_sim.env.locomotion import ScorpionResidualEnv
from scorpion_sim.env.randomize import EpisodePerturbation
from scorpion_sim.train import train_ppo


def test_residual_env_passes_gymnasium_check_env() -> None:
    """Verify ScorpionResidualEnv adheres strictly to the Gymnasium API."""
    env = ScorpionResidualEnv(enable_randomization=False)
    try:
        check_env(env, skip_render_check=True)
    finally:
        env.close()


def test_residual_env_records_locked_leg_history() -> None:
    """Verify 4-step history buffer captures tracking error on a locked leg."""
    env = ScorpionResidualEnv(enable_randomization=False)
    try:
        obs, _ = env.reset(seed=7)
        assert obs.shape == (124,)
        env.perturbation = EpisodePerturbation(
            table_friction=0.9,
            locked_legs=(1,),
            tail_pose=np.array([0.0, 0.55, 1.35, 1.15], dtype=np.float64),
            tail_payload_n=0.5,
        )
        for _ in range(5):
            obs, reward, terminated, truncated, info = env.step(np.zeros(16, dtype=np.float32))
            assert np.all(np.isfinite(obs))
            assert np.isfinite(reward)
            assert not terminated
            assert not truncated
            assert info["locked_legs"] == (1,)

        # Last 64 elements are 4 steps x 16 tracking errors
        hist = obs[-64:].reshape(4, 16)
        assert np.any(np.abs(hist) > 1e-4)
    finally:
        env.close()


def test_multiprocess_ppo_smoke_and_onnx_export(tmp_path: Path) -> None:
    """Verify SubprocVecEnv PPO training and verified ONNX export end-to-end."""
    run_dir = tmp_path / "ppo_smoke"
    onnx_path = tmp_path / "scorpion_smoke.onnx"

    model_path = train_ppo(
        total_timesteps=256,
        n_envs=2,
        out_dir=run_dir,
        onnx_out=onnx_path,
    )
    assert model_path.exists()
    assert onnx_path.exists()
    assert onnx_path.stat().st_size > 1000
