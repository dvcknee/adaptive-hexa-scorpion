"""Tests for 50 Hz ONNX inference, cliff safety reflex, and torque monitoring."""

from pathlib import Path

import mujoco
import numpy as np

from scorpion_sim.env.hybrid_brain import (
    AutonomousBrain,
    TorqueMonitor,
    apply_cliff_safety,
)
from scorpion_sim.mujoco_infer import OnnxResidualPolicy
from scorpion_sim.train import train_ppo
from scorpion_sim.view_model import DEFAULT_SCENE_PATH, apply_default_pose


def test_apply_cliff_safety_blocks_forward_only() -> None:
    """Verify cliff reflex stops forward drive at drop-off while allowing reverse."""
    vx, triggered = apply_cliff_safety(1.0, cliff_left=0.047, cliff_right=0.047)
    assert vx == 1.0
    assert triggered is False

    vx, triggered = apply_cliff_safety(1.0, cliff_left=0.12, cliff_right=0.047)
    assert vx == 0.0
    assert triggered is True

    vx, triggered = apply_cliff_safety(-0.8, cliff_left=-1.0, cliff_right=0.047)
    assert vx == -0.8
    assert triggered is True


def test_autonomous_brain_and_torque_monitor_in_mujoco() -> None:
    """Verify AutonomousBrain steps cleanly and TorqueMonitor formats Phase 2 summary."""
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_SCENE_PATH))
    data = mujoco.MjData(model)
    apply_default_pose(model, data)
    mujoco.mj_forward(model, data)

    brain = AutonomousBrain()
    brain.bind(model)
    monitor = TorqueMonitor()

    for _ in range(20):
        vx, wz = brain.step(0.02, data)
        assert vx > 0.0
        assert wz == 0.0
        mujoco.mj_step(model, data)
        monitor.update(data.actuator_force)

    summary = monitor.format_summary()
    assert "Peak Actuator Torques" in summary
    assert monitor.max_tail_base_nm > 0.0


def test_autonomous_brain_retreat_turn_and_stall_recovery() -> None:
    """Verify AutonomousBrain completes RETREAT -> TURN -> PATROL without timer lockup."""
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_SCENE_PATH))
    data = mujoco.MjData(model)
    apply_default_pose(model, data)
    mujoco.mj_forward(model, data)

    brain = AutonomousBrain()
    brain.bind(model)
    brain.reset(data)

    cl_adr = brain._sensor_ids["cliff_left"]
    cr_adr = brain._sensor_ids["cliff_right"]
    data.sensordata[cl_adr] = 0.15
    data.sensordata[cr_adr] = 0.047

    brain.step(0.02, data)
    assert brain.state == "PATROL"
    vx, wz = brain.step(0.02, data)
    assert brain.state == "RETREAT"
    assert brain.turn_dir == -1.0

    # Keep cliff triggered briefly, then clear it; RETREAT must not reset infinitely
    for _ in range(10):
        vx, wz = brain.step(0.02, data)
    data.sensordata[cl_adr] = 0.047
    for _ in range(33):
        vx, wz = brain.step(0.02, data)
    assert brain.state == "TURN"
    assert vx > -0.2
    assert wz < 0.0

    # Complete turn via timeout fallback when torso is stationary
    for _ in range(95):
        brain.step(0.02, data)
    assert brain.state == "PATROL"

    # Stationary torso during PATROL triggers stall recovery (RETREAT -> TURN)
    states: list[str] = []
    for _ in range(85):
        brain.step(0.02, data)
        states.append(brain.state)
    assert "RETREAT" in states


def test_onnx_residual_policy_runs_50hz_inference(tmp_path: Path) -> None:
    """Verify OnnxResidualPolicy loads an exported .onnx and outputs bounded residuals."""
    onnx_path = tmp_path / "policy.onnx"
    train_ppo(
        total_timesteps=128,
        n_envs=1,
        out_dir=tmp_path / "run",
        onnx_out=onnx_path,
    )

    model = mujoco.MjModel.from_xml_path(str(DEFAULT_SCENE_PATH))
    data = mujoco.MjData(model)
    apply_default_pose(model, data)
    mujoco.mj_forward(model, data)

    policy = OnnxResidualPolicy(model, onnx_path)
    assert policy.session is not None
    res = policy.predict_residual(data, vx_cmd=1.0, wz_cmd=0.0)
    assert res.shape == (16,)
    assert np.all(np.isfinite(res))
    assert np.all(np.abs(res) <= 0.25 + 1e-6)
