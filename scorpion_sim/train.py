"""Multiprocess CPU PPO trainer for Adaptive Scorpion Residual RL."""

import argparse
import tomllib
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from scorpion_sim.env.locomotion import LocomotionConfig, ScorpionResidualEnv
from scorpion_sim.env.randomize import RandomizationConfig
from scorpion_sim.export_onnx import export_actor_onnx

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "residual_ppo.toml"


def load_train_config(config_path: Path) -> dict:
    """Load TOML training configuration using Python stdlib tomllib."""
    with config_path.open("rb") as f:
        return tomllib.load(f)


def make_env(env_cfg: LocomotionConfig, rand_cfg: RandomizationConfig, seed: int):
    """Factory returning a seeded ScorpionResidualEnv thunk for SubprocVecEnv."""

    def _init() -> ScorpionResidualEnv:
        env = ScorpionResidualEnv(env_config=env_cfg, rand_config=rand_cfg)
        env.reset(seed=seed)
        return env

    return _init


def train_ppo(
    config_path: Path = DEFAULT_CONFIG_PATH,
    total_timesteps: int | None = None,
    n_envs: int | None = None,
    out_dir: Path = Path("runs/ppo_scorpion"),
    onnx_out: Path | None = Path("models/scorpion_residual.onnx"),
    resume_from: Path | None = None,
) -> Path:
    """Train Residual PPO on parallel CPU workers and optionally export ONNX."""
    cfg = load_train_config(config_path)
    env_section = cfg["env"]
    rand_section = cfg["randomization"]
    ppo_section = cfg["ppo"]

    env_cfg = LocomotionConfig(
        frame_skip=int(env_section["frame_skip"]),
        max_episode_steps=int(env_section["max_episode_steps"]),
        residual_scale=float(env_section["residual_scale"]),
        history_len=int(env_section["history_len"]),
    )
    rand_cfg = RandomizationConfig(
        friction_min=float(rand_section["friction_min"]),
        friction_max=float(rand_section["friction_max"]),
        max_locked_legs=int(rand_section["max_locked_legs"]),
        fault_prob=float(rand_section["fault_prob"]),
        max_tail_payload_n=float(rand_section["max_tail_payload_n"]),
    )

    workers = int(n_envs or ppo_section["n_envs"])
    steps = int(total_timesteps or ppo_section["total_timesteps"])

    if workers > 1:
        vec_env = SubprocVecEnv([make_env(env_cfg, rand_cfg, 100 + i) for i in range(workers)])
    else:
        vec_env = DummyVecEnv([make_env(env_cfg, rand_cfg, 100)])

    if resume_from is not None and resume_from.exists():
        model = PPO.load(str(resume_from), env=vec_env, device="cpu")
    else:
        model = PPO(
            "MlpPolicy",
            vec_env,
            learning_rate=float(ppo_section["learning_rate"]),
            n_steps=int(ppo_section["n_steps"]),
            batch_size=int(ppo_section["batch_size"]),
            n_epochs=int(ppo_section["n_epochs"]),
            gamma=float(ppo_section["gamma"]),
            gae_lambda=float(ppo_section["gae_lambda"]),
            clip_range=float(ppo_section["clip_range"]),
            ent_coef=float(ppo_section["ent_coef"]),
            policy_kwargs={"net_arch": list(ppo_section["net_arch"])},
            device="cpu",
            verbose=1,
        )

    try:
        model.learn(
            total_timesteps=steps,
            reset_num_timesteps=(resume_from is None or not resume_from.exists()),
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        model_path = out_dir / "model.zip"
        model.save(str(model_path))
    finally:
        vec_env.close()

    if onnx_out is not None:
        export_actor_onnx(model_path, onnx_out)
    return model_path


def main() -> None:
    """CLI entrypoint for training Residual PPO."""
    parser = argparse.ArgumentParser(description="Train Residual PPO on Scorpion.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--total-timesteps", type=int, default=None)
    parser.add_argument("--n-envs", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/ppo_scorpion"))
    parser.add_argument("--onnx-out", type=Path, default=Path("models/scorpion_residual.onnx"))
    parser.add_argument("--resume", type=Path, default=None)
    args = parser.parse_args()

    model_path = train_ppo(
        config_path=args.config,
        total_timesteps=args.total_timesteps,
        n_envs=args.n_envs,
        out_dir=args.out_dir,
        onnx_out=args.onnx_out,
        resume_from=args.resume,
    )
    print(f"Saved PPO checkpoint to: {model_path}")


if __name__ == "__main__":
    main()
