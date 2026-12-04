"""50 Hz binary UART protocol (47B command / 27B telemetry) with CRC-8 for Phase 2 MCU."""

import struct
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from scorpion_runtime.bridge import TAIL_JOINT_NAMES, BridgeState
from scorpion_sim.env.baseline_tetrapod import LEG_NAMES

CMD_SOF = b"\xaa\x55"
TLM_SOF = b"\x55\xaa"
CMD_BODY_FMT = "<BB20hh"  # seq(u8), flags(u8), 20 targets_mrad(i16), gripper_mrad(i16) -> 44B
TLM_BODY_FMT = "<B4h3h2H5s"  # seq(u8), quat(4*i16), gyro(3*i16), cliffs_mm(2*u16), res(5B) -> 24B
CMD_FRAME_SIZE = 2 + struct.calcsize(CMD_BODY_FMT) + 1  # 47 bytes
TLM_FRAME_SIZE = 2 + struct.calcsize(TLM_BODY_FMT) + 1  # 27 bytes

JOINT_NAMES_20 = [
    f"{leg}_{part}" for leg in LEG_NAMES for part in ("hip_yaw", "femur_pitch")
] + list(TAIL_JOINT_NAMES)


def crc8(data: bytes) -> int:
    """Compute CRC-8 (poly=0x07, init=0x00) matching embedded STM32/ESP32 firmware."""
    crc = 0
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = ((crc << 1) ^ 0x07) & 0xFF if (crc & 0x80) else (crc << 1) & 0xFF
    return crc


@dataclass(frozen=True)
class CommandPacket:
    """Decoded 50 Hz Host -> MCU actuator command."""

    seq: int
    targets_rad: list[float]
    gripper_rad: float = 0.0
    magnet_on: bool = False
    enable_servos: bool = True


@dataclass(frozen=True)
class TelemetryPacket:
    """Decoded 50 Hz MCU -> Host sensor telemetry."""

    seq: int
    imu_quat_wxyz: list[float]
    imu_gyro_xyz: list[float]
    cliff_left_m: float
    cliff_right_m: float
    vbat_mv: int = 0


def pack_command(pkt: CommandPacket) -> bytes:
    """Pack a 47-byte binary UART command frame with CRC-8."""
    if len(pkt.targets_rad) != 20:
        raise ValueError(f"Expected 20 joint targets, got {len(pkt.targets_rad)}")
    flags = (1 if pkt.magnet_on else 0) | (2 if pkt.enable_servos else 0)
    mrad = [int(np.clip(round(v * 1000.0), -32000, 32000)) for v in pkt.targets_rad]
    grip_mrad = int(np.clip(round(pkt.gripper_rad * 1000.0), -32000, 32000))
    body = struct.pack(CMD_BODY_FMT, pkt.seq & 0xFF, flags, *mrad, grip_mrad)
    return CMD_SOF + body + bytes([crc8(body)])


def unpack_command(frame: bytes) -> CommandPacket:
    """Validate and unpack a 47-byte command frame (raises ValueError on bad SOF/CRC)."""
    if len(frame) != CMD_FRAME_SIZE or frame[:2] != CMD_SOF:
        raise ValueError("Invalid command frame header or length")
    body = frame[2:-1]
    if frame[-1] != crc8(body):
        raise ValueError("Command frame CRC-8 mismatch")
    fields = struct.unpack(CMD_BODY_FMT, body)
    seq = fields[0]
    flags = fields[1]
    targets_rad = [v / 1000.0 for v in fields[2:22]]
    gripper_rad = fields[22] / 1000.0
    return CommandPacket(
        seq=seq,
        targets_rad=targets_rad,
        gripper_rad=gripper_rad,
        magnet_on=bool(flags & 1),
        enable_servos=bool(flags & 2),
    )


def pack_telemetry(pkt: TelemetryPacket) -> bytes:
    """Pack a 27-byte binary MCU telemetry frame with CRC-8."""
    if len(pkt.imu_quat_wxyz) != 4 or len(pkt.imu_gyro_xyz) != 3:
        raise ValueError("Invalid IMU quaternion or gyro length")
    q_i16 = [int(np.clip(round(v * 10000.0), -32767, 32767)) for v in pkt.imu_quat_wxyz]
    g_i16 = [int(np.clip(round(v * 1000.0), -32767, 32767)) for v in pkt.imu_gyro_xyz]
    cl_mm = int(np.clip(round(pkt.cliff_left_m * 1000.0), 0, 65535))
    cr_mm = int(np.clip(round(pkt.cliff_right_m * 1000.0), 0, 65535))
    reserved = struct.pack("<H3x", int(np.clip(pkt.vbat_mv, 0, 65535)))
    body = struct.pack(TLM_BODY_FMT, pkt.seq & 0xFF, *q_i16, *g_i16, cl_mm, cr_mm, reserved)
    return TLM_SOF + body + bytes([crc8(body)])


def unpack_telemetry(frame: bytes) -> TelemetryPacket:
    """Validate and unpack a 27-byte MCU telemetry frame."""
    if len(frame) != TLM_FRAME_SIZE or frame[:2] != TLM_SOF:
        raise ValueError("Invalid telemetry frame header or length")
    body = frame[2:-1]
    if frame[-1] != crc8(body):
        raise ValueError("Telemetry frame CRC-8 mismatch")
    fields = struct.unpack(TLM_BODY_FMT, body)
    seq = fields[0]
    quat = [v / 10000.0 for v in fields[1:5]]
    gyro = [v / 1000.0 for v in fields[5:8]]
    cl_m = fields[8] / 1000.0
    cr_m = fields[9] / 1000.0
    vbat_mv = struct.unpack("<H3x", fields[10])[0]
    return TelemetryPacket(
        seq=seq,
        imu_quat_wxyz=quat,
        imu_gyro_xyz=gyro,
        cliff_left_m=cl_m,
        cliff_right_m=cr_m,
        vbat_mv=vbat_mv,
    )


class SerialTransport(Protocol):
    """Minimal byte-stream interface satisfied by pyserial.Serial and MockSerialTransport."""

    def write(self, data: bytes) -> int: ...
    def read(self, size: int) -> bytes: ...


@dataclass
class MockSerialTransport:
    """In-memory SIL MCU responder echoing valid 27-byte telemetry for 47-byte commands."""

    last_cmd: CommandPacket | None = None
    cliff_left_m: float = 0.048
    cliff_right_m: float = 0.048
    vbat_mv: int = 7600
    _rx_buf: bytearray = field(default_factory=bytearray)

    def write(self, data: bytes) -> int:
        cmd = unpack_command(data)
        self.last_cmd = cmd
        tlm = TelemetryPacket(
            seq=cmd.seq,
            imu_quat_wxyz=[1.0, 0.0, 0.0, 0.0],
            imu_gyro_xyz=[0.0, 0.0, 0.0],
            cliff_left_m=self.cliff_left_m,
            cliff_right_m=self.cliff_right_m,
            vbat_mv=self.vbat_mv,
        )
        self._rx_buf.extend(pack_telemetry(tlm))
        return len(data)

    def read(self, size: int) -> bytes:
        chunk = bytes(self._rx_buf[:size])
        del self._rx_buf[:size]
        return chunk


@dataclass
class ScorpionHardwareCore:
    """50 Hz host-side UART driver mirroring ScorpionPlantCore's step() contract."""

    transport: SerialTransport
    ctrl_dt: float = 0.02
    _seq: int = 0
    _targets: list[float] = field(default_factory=lambda: [0.0] * 16 + [0.0, 0.18, 0.70, 0.90])
    _last_quat: list[float] = field(default_factory=lambda: [1.0, 0.0, 0.0, 0.0])
    _last_gyro: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    _last_cliffs: tuple[float, float] = (0.048, 0.048)

    def set_joint_targets(self, targets_20: list[float]) -> None:
        """Update latest 20-DOF joint target angles in radians."""
        if len(targets_20) == 20:
            self._targets = [float(v) for v in targets_20]

    def step(self) -> BridgeState:
        """Send 47B command frame over UART and parse 27B MCU telemetry frame."""
        self._seq = (self._seq + 1) & 0xFF
        pkt = CommandPacket(seq=self._seq, targets_rad=self._targets)
        self.transport.write(pack_command(pkt))
        raw = self.transport.read(TLM_FRAME_SIZE)
        if len(raw) == TLM_FRAME_SIZE:
            tlm = unpack_telemetry(raw)
            self._last_quat = tlm.imu_quat_wxyz
            self._last_gyro = tlm.imu_gyro_xyz
            self._last_cliffs = (tlm.cliff_left_m, tlm.cliff_right_m)

        return BridgeState(
            joint_names=JOINT_NAMES_20,
            joint_positions=list(self._targets),
            joint_velocities=[0.0] * 20,
            imu_quat_wxyz=list(self._last_quat),
            imu_gyro_xyz=list(self._last_gyro),
            cliff_left_m=self._last_cliffs[0],
            cliff_right_m=self._last_cliffs[1],
            torso_pos_xyz=[0.0, 0.0, 0.056],
            locked_legs=[],
        )
