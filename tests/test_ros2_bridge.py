"""Tests for the decoupled 50 Hz ROS 2 bridge core."""

from pathlib import Path

from scorpion_runtime.bridge import (
    ScorpionBridgeCore,
    ScorpionControllerCore,
    ScorpionPlantCore,
)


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


def test_split_controller_and_plant_closed_loop() -> None:
    """Verify decoupled ScorpionControllerCore + ScorpionPlantCore walk forward over 20-DOF targets."""
    plant = ScorpionPlantCore()
    ctrl = ScorpionControllerCore(onnx_path=Path("models/scorpion_residual.onnx"))
    ctrl.set_cmd_vel(1.0, 0.0)

    state = plant.step()
    for _ in range(50):
        targets = ctrl.compute_targets(
            state.joint_positions,
            state.joint_velocities,
            state.imu_quat_wxyz,
            state.imu_gyro_xyz,
            state.cliff_left_m,
            state.cliff_right_m,
            torso_xy=(state.torso_pos_xyz[0], state.torso_pos_xyz[1]),
        )
        assert len(targets) == 20
        plant.set_joint_targets(targets)
        state = plant.step()

    assert state.torso_pos_xyz[0] > 0.05
    assert state.torso_pos_xyz[2] > 0.03
