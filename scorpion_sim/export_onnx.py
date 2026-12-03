"""Export trained Stable-Baselines3 PPO actor policy to standalone ONNX."""

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from stable_baselines3 import PPO


class OnnxActorWrapper(torch.nn.Module):
    """Deterministic actor network matching SB3 predict(..., deterministic=True)."""

    def __init__(self, policy) -> None:
        super().__init__()
        self.policy_net = policy.mlp_extractor.policy_net
        self.action_net = policy.action_net

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        features = self.policy_net(obs)
        actions = self.action_net(features)
        return torch.clamp(actions, -1.0, 1.0)


def export_actor_onnx(model_path: Path, onnx_path: Path) -> Path:
    """Export an SB3 PPO .zip checkpoint to a verified .onnx file."""
    model = PPO.load(str(model_path), device="cpu")
    actor = OnnxActorWrapper(model.policy).eval()
    obs_dim = int(model.observation_space.shape[0])
    dummy_obs = torch.zeros((1, obs_dim), dtype=torch.float32)

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        actor,
        dummy_obs,
        str(onnx_path),
        input_names=["obs"],
        output_names=["action"],
        dynamic_axes={"obs": {0: "batch"}, "action": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )

    # Verify numerical parity between SB3 predict and ONNX Runtime
    test_obs = np.random.default_rng(42).normal(size=(1, obs_dim)).astype(np.float32)
    sb3_act, _ = model.predict(test_obs, deterministic=True)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_act = sess.run(["action"], {"obs": test_obs})[0]
    max_diff = float(np.max(np.abs(sb3_act - ort_act)))
    if max_diff > 1e-4:
        raise RuntimeError(f"ONNX export mismatch: max_diff={max_diff:.6f}")

    return onnx_path


def main() -> None:
    """CLI entrypoint for exporting a trained PPO checkpoint to ONNX."""
    parser = argparse.ArgumentParser(description="Export SB3 PPO policy to ONNX.")
    parser.add_argument("--model", type=Path, default=Path("runs/ppo_scorpion/model.zip"))
    parser.add_argument("--out", type=Path, default=Path("models/scorpion_residual.onnx"))
    args = parser.parse_args()

    out = export_actor_onnx(args.model, args.out)
    print(f"Exported and verified ONNX policy at: {out}")


if __name__ == "__main__":
    main()
