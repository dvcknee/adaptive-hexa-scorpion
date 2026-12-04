"""SIL tests for Phase 2 50 Hz binary UART protocol and hardware loopback."""

from pathlib import Path

import pytest

from scorpion_runtime.bridge import ScorpionControllerCore
from scorpion_runtime.serial_protocol import (
    CMD_FRAME_SIZE,
    TLM_FRAME_SIZE,
    CommandPacket,
    MockSerialTransport,
    ScorpionHardwareCore,
    TelemetryPacket,
    pack_command,
    pack_telemetry,
    unpack_command,
    unpack_telemetry,
)


def test_command_and_telemetry_roundtrip_and_crc() -> None:
    """Verify 47B command and 27B telemetry packing, unpacking, and CRC-8 rejection."""
    targets = [0.1 * (i % 5 - 2) for i in range(20)]
    cmd = CommandPacket(seq=42, targets_rad=targets, gripper_rad=0.45, magnet_on=True)
    raw_cmd = pack_command(cmd)
    assert len(raw_cmd) == CMD_FRAME_SIZE

    decoded_cmd = unpack_command(raw_cmd)
    assert decoded_cmd.seq == 42
    assert decoded_cmd.magnet_on is True
    assert decoded_cmd.enable_servos is True
    assert pytest.approx(decoded_cmd.gripper_rad, abs=1e-3) == 0.45
    assert pytest.approx(decoded_cmd.targets_rad, abs=1e-3) == targets

    bad_cmd = bytearray(raw_cmd)
    bad_cmd[-1] ^= 0xFF
    with pytest.raises(ValueError, match="CRC-8"):
        unpack_command(bytes(bad_cmd))

    tlm = TelemetryPacket(
        seq=42,
        imu_quat_wxyz=[0.99, 0.01, -0.02, 0.14],
        imu_gyro_xyz=[0.05, -0.03, 0.22],
        cliff_left_m=0.049,
        cliff_right_m=0.051,
        vbat_mv=7480,
    )
    raw_tlm = pack_telemetry(tlm)
    assert len(raw_tlm) == TLM_FRAME_SIZE
    decoded_tlm = unpack_telemetry(raw_tlm)
    assert decoded_tlm.vbat_mv == 7480
    assert pytest.approx(decoded_tlm.cliff_left_m, abs=1e-3) == 0.049
    assert pytest.approx(decoded_tlm.imu_quat_wxyz, abs=1e-3) == [0.99, 0.01, -0.02, 0.14]


def test_controller_and_hardware_core_sil_loopback() -> None:
    """Verify ScorpionControllerCore drives ScorpionHardwareCore over MockSerialTransport."""
    transport = MockSerialTransport()
    hw = ScorpionHardwareCore(transport=transport)
    ctrl = ScorpionControllerCore(onnx_path=Path("models/scorpion_residual.onnx"))
    ctrl.set_cmd_vel(0.85, 0.0)

    state = hw.step()
    for _ in range(15):
        targets = ctrl.compute_targets(
            state.joint_positions,
            state.joint_velocities,
            state.imu_quat_wxyz,
            state.imu_gyro_xyz,
            state.cliff_left_m,
            state.cliff_right_m,
        )
        hw.set_joint_targets(targets)
        state = hw.step()

    assert transport.last_cmd is not None
    assert transport.last_cmd.seq == 16
    assert len(state.joint_positions) == 20
    assert any(abs(v) > 0.01 for v in state.joint_positions[:16])
