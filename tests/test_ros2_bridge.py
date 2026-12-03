"""Tests for the decoupled 50 Hz ROS 2 bridge core."""

from pathlib import Path

from scorpion_runtime.bridge import ScorpionBridgeCore


def test_bridge_core_steps_and_publishes_telemetry() -> None:
    """Verify ScorpionBridgeCore runs 50 Hz control and returns valid 20-joint telemetry."""
    core = ScorpionBridgeCore(onnx_path=Path("models/scorpion_residual.onnx"))
    core.set_cmd_vel(0.85, 0.0)

    state = None
    for _ in range(25):
        state = core.step()

    assert state is not None
    assert len(state.joint_names) == 20
    assert len(state.joint_positions) == 20
    assert len(state.joint_velocities) == 20
    assert len(state.imu_quat_wxyz) == 4
    assert len(state.imu_gyro_xyz) == 3
    assert state.torso_pos_xyz[2] > 0.03
    assert state.cliff_left_m > 0.0


def test_bridge_core_fault_injection_and_auto_mode() -> None:
    """Verify fault leg locking and autonomous mode toggle in ScorpionBridgeCore."""
    core = ScorpionBridgeCore(onnx_path=Path("models/scorpion_residual.onnx"))
    core.set_fault_legs([1, 6, 99])
    core.set_auto_mode(True)

    state = core.step()
    assert state.locked_legs == [1, 6]
    assert core.auto_mode is True
