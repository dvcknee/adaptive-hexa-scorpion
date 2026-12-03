"""Headless 50 Hz MuJoCo + ONNX bridge core for ROS 2 Humble integration."""

from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from scorpion_sim.env.baseline_tetrapod import LEG_NAMES, TetrapodGait
from scorpion_sim.env.hybrid_brain import AutonomousBrain, apply_cliff_safety
from scorpion_sim.env.tail_ik import GRIPPER_OPEN_CMD, TailIKSolver
from scorpion_sim.mujoco_infer import OnnxResidualPolicy
from scorpion_sim.view_model import DEFAULT_SCENE_PATH, apply_default_pose

TAIL_JOINT_NAMES = ("tail_yaw", "tail_pitch_1", "tail_pitch_2", "tail_pitch_3")


@dataclass
class BridgeState:
    """Snapshot of robot telemetry published at 50 Hz by the ROS 2 node."""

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
class ScorpionBridgeCore:
    """Pure-Python 50 Hz simulation core decoupled from rclpy for unit testing."""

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
