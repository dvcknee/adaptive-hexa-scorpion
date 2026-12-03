"""Bootstrap smoke tests for core robotics dependencies."""

import importlib


def test_core_dependencies_importable() -> None:
    """Verify that simulation, RL, and ONNX packages load cleanly."""
    for module_name in ("mujoco", "numpy", "gymnasium", "stable_baselines3", "onnx", "onnxruntime"):
        module = importlib.import_module(module_name)
        assert module is not None
