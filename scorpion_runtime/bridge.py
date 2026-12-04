"""Headless 50 Hz MuJoCo plant, decoupled ONNX controller, and unified ROS 2 bridge."""

import math
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort

from scorpion_sim.env.baseline_tetrapod import LEG_NAMES, TetrapodGait
from scorpion_sim.env.hybrid_brain import AutonomousBrain, apply_cliff_safety
from scorpion_sim.env.tail_ik import GRIPPER_OPEN_CMD, TailIKSolver
from scorpion_sim.mujoco_infer import OnnxResidualPolicy
from scorpion_sim.view_model import DEFAULT_SCENE_PATH, apply_default_pose

TAIL_JOINT_NAMES = ("tail_yaw", "tail_pitch_1", "tail_pitch_2", "tail_pitch_3")


def _quat_to_yaw(quat: list[float]) -> float:
    w, x, y, z = quat
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


@dataclass
class BridgeState:
    """Snapshot of robot telemetry published at 50 Hz by the ROS 2 plant node."""

    joint_names: list[str]
    joint_positions: list[float]
    joint_velocities: list[float]
    imu_quat_wxyz: list[float]
    imu_gyro_xyz: list[float]
    cliff_left_m: float
    cliff_right_m: float
    torso_pos_xyz: list[float]
    locked_legs: list[int]


@dataclass
class ScorpionPlantCore:
    """Pure MuJoCo plant: consumes 20-DOF /joint_targets and emits 50 Hz telemetry."""

    scene_path: Path = DEFAULT_SCENE_PATH
    frame_skip: int = 10

    def __post_init__(self) -> None:
        self.model = mujoco.MjModel.from_xml_path(str(self.scene_path))
        self.data = mujoco.MjData(self.model)
        apply_default_pose(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

        self.gait = TetrapodGait(self.model)
        self.ik = TailIKSolver(self.model)
        self.ctrl_dt = float(self.frame_skip * self.model.opt.timestep)

        self._torso_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "torso")
        self._imu_quat_adr = int(
            self.model.sensor_adr[
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_quat")
            ]
        )
        self._imu_gyro_adr = int(
            self.model.sensor_adr[
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_gyro")
            ]
        )
        self._cliff_l_adr = int(
            self.model.sensor_adr[
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "cliff_left")
            ]
        )
        self._cliff_r_adr = int(
            self.model.sensor_adr[
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "cliff_right")
            ]
        )

        self.leg_joint_names = [
            f"{leg}_{part}" for leg in LEG_NAMES for part in ("hip_yaw", "femur_pitch")
        ]
        self.joint_names = self.leg_joint_names + list(TAIL_JOINT_NAMES)
        jids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in self.joint_names]
        self._qpos_idx = np.array([self.model.jnt_qposadr[j] for j in jids], dtype=np.int32)
        self._dof_idx = np.array([self.model.jnt_dofadr[j] for j in jids], dtype=np.int32)
        self._targets = np.array(
            [0.0] * 16 + [0.0, 0.18, 0.70, 0.90],
            dtype=np.float64,
        )

    def set_joint_targets(self, targets_20: list[float]) -> None:
        """Store latest 20-DOF target angles [16 legs + 4 tail]."""
        if len(targets_20) == 20:
            self._targets = np.asarray(targets_20, dtype=np.float64)

    def step(self, locked_legs: list[int] | None = None) -> BridgeState:
        """Advance MuJoCo by one 50 Hz step and return sensor telemetry."""
        self.gait.apply(self.data, self._targets[:16])
        self.ik.apply(self.data, self._targets[16:20], gripper_close=GRIPPER_OPEN_CMD)

        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        cl = float(self.data.sensordata[self._cliff_l_adr])
        cr = float(self.data.sensordata[self._cliff_r_adr])
        quat = self.data.sensordata[self._imu_quat_adr : self._imu_quat_adr + 4]
        gyro = self.data.sensordata[self._imu_gyro_adr : self._imu_gyro_adr + 3]
        torso_pos = self.data.xpos[self._torso_id]

        return BridgeState(
            joint_names=self.joint_names,
            joint_positions=self.data.qpos[self._qpos_idx].astype(float).tolist(),
            joint_velocities=self.data.qvel[self._dof_idx].astype(float).tolist(),
            imu_quat_wxyz=quat.astype(float).tolist(),
            imu_gyro_xyz=gyro.astype(float).tolist(),
            cliff_left_m=cl,
            cliff_right_m=cr,
            torso_pos_xyz=torso_pos.astype(float).tolist(),
            locked_legs=locked_legs or [],
        )


@dataclass
class ScorpionControllerCore:
    """Decoupled 50 Hz policy + CPG + patrol controller (no MjData dependency)."""

    onnx_path: Path = Path("models/scorpion_residual.onnx")
    scene_path: Path = DEFAULT_SCENE_PATH
    ctrl_dt: float = 0.02
    residual_scale: float = 0.25
    history_len: int = 4
    vx_cmd: float = 0.0
    wz_cmd: float = 0.0
    auto_mode: bool = False
    locked_legs: set[int] = field(default_factory=set)

    def __post_init__(self) -> None:
        model = mujoco.MjModel.from_xml_path(str(self.scene_path))
        self.gait = TetrapodGait(model)
        leg_names = [f"{leg}_{part}" for leg in LEG_NAMES for part in ("hip_yaw", "femur_pitch")]
        leg_jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in leg_names]
        self.leg_limits = np.array([model.jnt_range[j] for j in leg_jids], dtype=np.float64)

        self.session: ort.InferenceSession | None = None
        if self.onnx_path.exists():
            self.session = ort.InferenceSession(
                str(self.onnx_path), providers=["CPUExecutionProvider"]
            )

        self.prev_action = np.zeros(16, dtype=np.float32)
        self.last_targets = np.zeros(16, dtype=np.float64)
        self.err_history: deque[np.ndarray] = deque(maxlen=self.history_len)
        for _ in range(self.history_len):
            self.err_history.append(np.zeros(16, dtype=np.float64))
        self._rot_buf = np.zeros(9, dtype=np.float64)
        self._tail_neutral = np.array([0.0, 0.18, 0.70, 0.90], dtype=np.float64)

        # Patrol state decoupled from MjData
        self._patrol_state = "PATROL"
        self._state_timer = 0.0
        self._turn_dir = 1.0
        self._cliff_streak = 0
        self._turn_start_yaw = 0.0
        self._target_yaw: float | None = None
        self._stall_timer = 0.0
        self._stall_anchor_xy: np.ndarray | None = None
        self._smooth_vx = 0.0
        self._smooth_wz = 0.0

    def set_cmd_vel(self, vx: float, wz: float) -> None:
        """Update manual velocity command clipped to safe bounds."""
        self.vx_cmd = float(np.clip(vx, -1.0, 1.0))
        self.wz_cmd = float(np.clip(wz, -1.0, 1.0))

    def set_fault_legs(self, indices: list[int]) -> None:
        """Set active locked-leg indices in [0..7]."""
        self.locked_legs = {int(i) for i in indices if 0 <= int(i) < 8}

    def set_auto_mode(self, enabled: bool) -> None:
        """Toggle autonomous tabletop patrol mode."""
        if enabled and not self.auto_mode:
            self._patrol_state = "PATROL"
            self._state_timer = 0.0
            self._cliff_streak = 0
            self._stall_timer = 0.0
            self._target_yaw = None
            self._stall_anchor_xy = None
            self._smooth_vx = 0.0
            self._smooth_wz = 0.0
        self.auto_mode = bool(enabled)

    def _step_patrol(
        self,
        cliff_left_m: float,
        cliff_right_m: float,
        imu_quat_wxyz: list[float],
        torso_xy: tuple[float, float] | None,
    ) -> tuple[float, float]:
        left_drop = cliff_left_m < 0.0 or cliff_left_m > 0.075
        right_drop = cliff_right_m < 0.0 or cliff_right_m > 0.075
        yaw = _quat_to_yaw(imu_quat_wxyz)
        xy = np.array(torso_xy if torso_xy is not None else (0.0, 0.0), dtype=np.float64)

        if self._target_yaw is None:
            self._target_yaw = yaw
        if self._stall_anchor_xy is None:
            self._stall_anchor_xy = xy

        self._state_timer += self.ctrl_dt
        if self._patrol_state == "PATROL":
            if left_drop or right_drop:
                self._cliff_streak += 1
                if cliff_left_m < 0.0 or cliff_right_m < 0.0 or self._cliff_streak >= 2:
                    self._enter_retreat(left_drop, right_drop)
            else:
                self._cliff_streak = 0

            if self._patrol_state == "PATROL" and torso_xy is not None:
                self._stall_timer += self.ctrl_dt
                if self._stall_timer >= 1.60:
                    moved = float(np.linalg.norm(xy - self._stall_anchor_xy))
                    self._stall_timer = 0.0
                    self._stall_anchor_xy = xy
                    if moved < 0.04:
                        self._enter_retreat(False, False)

        elif self._patrol_state == "RETREAT":
            safe = not left_drop and not right_drop
            if (safe and self._state_timer >= 0.65) or self._state_timer >= 1.40:
                self._patrol_state = "TURN"
                self._state_timer = 0.0
                self._turn_start_yaw = yaw

        elif self._patrol_state == "TURN" and (
            abs(_wrap_angle(yaw - self._turn_start_yaw)) >= 1.45 or self._state_timer >= 1.80
        ):
            self._patrol_state = "PATROL"
            self._state_timer = 0.0
            self._target_yaw = yaw
            self._stall_timer = 0.0
            self._stall_anchor_xy = xy

        if self._patrol_state == "RETREAT":
            target_vx, target_wz = -0.85, 0.0
        elif self._patrol_state == "TURN":
            target_vx, target_wz = 0.0, 0.90 * self._turn_dir
        else:
            target_vx = 0.85
            yaw_err = _wrap_angle(self._target_yaw - yaw)
            target_wz = 0.0 if abs(yaw_err) <= 0.03 else float(np.clip(1.2 * yaw_err, -0.55, 0.55))

        self._smooth_vx += float(np.clip(target_vx - self._smooth_vx, -3.5 * self.ctrl_dt, 3.5 * self.ctrl_dt))
        self._smooth_wz += float(np.clip(target_wz - self._smooth_wz, -4.0 * self.ctrl_dt, 4.0 * self.ctrl_dt))
        return self._smooth_vx, self._smooth_wz

    def _enter_retreat(self, left_drop: bool, right_drop: bool) -> None:
        self._patrol_state = "RETREAT"
        self._state_timer = 0.0
        self._cliff_streak = 0
        self._stall_timer = 0.0
        self._smooth_vx = min(self._smooth_vx, 0.0)
        self._smooth_wz = 0.0
        if left_drop and not right_drop:
            self._turn_dir = -1.0
        elif right_drop and not left_drop:
            self._turn_dir = 1.0
        else:
            self._turn_dir *= -1.0

    def compute_targets(
        self,
        joint_positions_20: list[float],
        joint_velocities_20: list[float],
        imu_quat_wxyz: list[float],
        imu_gyro_xyz: list[float],
        cliff_left_m: float,
        cliff_right_m: float,
        torso_xy: tuple[float, float] | None = None,
    ) -> list[float]:
        """Compute next 20-DOF joint target angles from sensor telemetry."""
        q_leg = np.asarray(joint_positions_20[:16], dtype=np.float64)
        self.err_history.append(self.last_targets - q_leg)

        if self.auto_mode:
            vx, wz = self._step_patrol(cliff_left_m, cliff_right_m, imu_quat_wxyz, torso_xy)
        else:
            vx, _ = apply_cliff_safety(self.vx_cmd, cliff_left_m, cliff_right_m, threshold_m=0.075)
            wz = self.wz_cmd

        if abs(vx) > 1e-3 or abs(wz) > 1e-3:
            cpg = self.gait.step(self.ctrl_dt, vx_cmd=vx, wz_cmd=wz)
            if vx > 0.05 and self.session is not None:
                mujoco.mju_quat2Mat(self._rot_buf, np.asarray(imu_quat_wxyz, dtype=np.float64))
                proj_grav = self._rot_buf.reshape(3, 3).T @ np.array(
                    [0.0, 0.0, -1.0], dtype=np.float64
                )
                dq_leg = 0.1 * np.asarray(joint_velocities_20[:16], dtype=np.float64)
                q_tail = np.asarray(joint_positions_20[16:20], dtype=np.float64)
                cmd = np.array([vx, wz], dtype=np.float64)
                hist = np.concatenate(list(self.err_history), axis=0)
                obs = np.concatenate(
                    [
                        np.asarray(imu_gyro_xyz, dtype=np.float64),
                        proj_grav,
                        cmd,
                        q_leg,
                        dq_leg,
                        q_tail,
                        self.prev_action,
                        hist,
                    ],
                    axis=0,
                ).astype(np.float32)[None, :]
                raw = self.session.run(["action"], {"obs": obs})[0][0]
                clipped = np.clip(raw, -1.0, 1.0).astype(np.float32)
                self.prev_action = clipped
                res = self.residual_scale * clipped.astype(np.float64)
            else:
                res = np.zeros(16, dtype=np.float64)
            leg_targets = np.clip(cpg + res, self.leg_limits[:, 0], self.leg_limits[:, 1])
        else:
            leg_targets = np.zeros(16, dtype=np.float64)

        for leg_idx in self.locked_legs:
            leg_targets[2 * leg_idx] = 0.0
            leg_targets[2 * leg_idx + 1] = 0.45

        self.last_targets = leg_targets.copy()
        return np.concatenate([leg_targets, self._tail_neutral], axis=0).astype(float).tolist()


@dataclass
class ScorpionBridgeCore:
    """Unified 50 Hz simulation + controller core (backward-compatible wrapper)."""

    onnx_path: Path = Path("models/scorpion_residual.onnx")
    scene_path: Path = DEFAULT_SCENE_PATH
    frame_skip: int = 10
    vx_cmd: float = 0.0
    wz_cmd: float = 0.0
    auto_mode: bool = False
    locked_legs: set[int] = field(default_factory=set)

    def __post_init__(self) -> None:
        self.model = mujoco.MjModel.from_xml_path(str(self.scene_path))
        self.data = mujoco.MjData(self.model)
        apply_default_pose(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

        self.gait = TetrapodGait(self.model)
        self.ik = TailIKSolver(self.model)
        self.brain = AutonomousBrain()
        self.brain.bind(self.model)
        self.policy = OnnxResidualPolicy(self.model, self.onnx_path)
        self.ctrl_dt = float(self.frame_skip * self.model.opt.timestep)

        self._torso_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "torso")
        self._imu_quat_adr = int(
            self.model.sensor_adr[
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_quat")
            ]
        )
        self._imu_gyro_adr = int(
            self.model.sensor_adr[
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_gyro")
            ]
        )

        self.leg_joint_names = [
            f"{leg}_{part}" for leg in LEG_NAMES for part in ("hip_yaw", "femur_pitch")
        ]
        self.joint_names = self.leg_joint_names + list(TAIL_JOINT_NAMES)
        jids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in self.joint_names]
        self._qpos_idx = np.array([self.model.jnt_qposadr[j] for j in jids], dtype=np.int32)
        self._dof_idx = np.array([self.model.jnt_dofadr[j] for j in jids], dtype=np.int32)
        self._tail_neutral = np.array([0.0, 0.18, 0.70, 0.90], dtype=np.float64)

    def set_cmd_vel(self, vx: float, wz: float) -> None:
        """Update manual velocity command clipped to safe bounds."""
        self.vx_cmd = float(np.clip(vx, -1.0, 1.0))
        self.wz_cmd = float(np.clip(wz, -1.0, 1.0))

    def set_fault_legs(self, indices: list[int]) -> None:
        """Set active locked-leg indices in [0..7]."""
        self.locked_legs = {int(i) for i in indices if 0 <= int(i) < 8}

    def set_auto_mode(self, enabled: bool) -> None:
        """Toggle autonomous tabletop patrol mode."""
        if enabled and not self.auto_mode:
            self.brain.reset(self.data)
        self.auto_mode = bool(enabled)

    def step(self) -> BridgeState:
        """Advance MuJoCo by one 50 Hz control step and return telemetry."""
        if self.auto_mode:
            vx, wz = self.brain.step(self.ctrl_dt, self.data)
        else:
            cl, cr = self.brain.read_cliffs(self.data)
            vx, _ = apply_cliff_safety(self.vx_cmd, cl, cr)
            wz = self.wz_cmd

        if abs(vx) > 1e-3 or abs(wz) > 1e-3:
            cpg = self.gait.step(self.ctrl_dt, vx_cmd=vx, wz_cmd=wz)
            res = (
                self.policy.predict_residual(self.data, vx, wz)
                if vx > 0.05
                else np.zeros(16, dtype=np.float64)
            )
            targets = np.clip(cpg + res, self.policy.leg_limits[:, 0], self.policy.leg_limits[:, 1])
        else:
            targets = np.zeros(16, dtype=np.float64)

        for leg_idx in self.locked_legs:
            targets[2 * leg_idx] = 0.0
            targets[2 * leg_idx + 1] = 0.45

        self.gait.apply(self.data, targets)
        self.ik.apply(self.data, self._tail_neutral, gripper_close=GRIPPER_OPEN_CMD)

        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        self.policy.record_tracking_error(self.data, targets)

        cl, cr = self.brain.read_cliffs(self.data)
        quat = self.data.sensordata[self._imu_quat_adr : self._imu_quat_adr + 4]
        gyro = self.data.sensordata[self._imu_gyro_adr : self._imu_gyro_adr + 3]
        torso_pos = self.data.xpos[self._torso_id]

        return BridgeState(
            joint_names=self.joint_names,
            joint_positions=self.data.qpos[self._qpos_idx].astype(float).tolist(),
            joint_velocities=self.data.qvel[self._dof_idx].astype(float).tolist(),
            imu_quat_wxyz=quat.astype(float).tolist(),
            imu_gyro_xyz=gyro.astype(float).tolist(),
            cliff_left_m=float(cl),
            cliff_right_m=float(cr),
            torso_pos_xyz=torso_pos.astype(float).tolist(),
            locked_legs=sorted(self.locked_legs),
        )
