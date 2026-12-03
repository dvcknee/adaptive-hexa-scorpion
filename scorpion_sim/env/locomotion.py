"""Gymnasium Residual RL locomotion environment for Adaptive Scorpion."""

from collections import deque
from dataclasses import dataclass
from typing import Any, ClassVar

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from scorpion_sim.env.baseline_tetrapod import LEG_NAMES, TetrapodGait
from scorpion_sim.env.randomize import (
    DomainRandomizer,
    EpisodePerturbation,
    RandomizationConfig,
)
from scorpion_sim.env.tail_ik import GRIPPER_OPEN_CMD, TailIKSolver
from scorpion_sim.view_model import DEFAULT_SCENE_PATH, apply_default_pose


@dataclass
class LocomotionConfig:
    """Environment timing, observation history, and residual scaling."""

    frame_skip: int = 10
    max_episode_steps: int = 400
    residual_scale: float = 0.25
    history_len: int = 4
    nominal_vx: float = 0.18
    nominal_wz: float = 0.90


class ScorpionResidualEnv(gym.Env):
    """Residual PPO over Tetrapod CPG with tail-angle & 4-step fault-history obs."""

    metadata: ClassVar[dict[str, Any]] = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(
        self,
        env_config: LocomotionConfig | None = None,
        rand_config: RandomizationConfig | None = None,
        enable_randomization: bool = True,
    ) -> None:
        super().__init__()
        self.cfg = env_config or LocomotionConfig()
        self.enable_randomization = enable_randomization

        self.model = mujoco.MjModel.from_xml_path(str(DEFAULT_SCENE_PATH))
        self.data = mujoco.MjData(self.model)
        self.gait = TetrapodGait(self.model)
        self.ik = TailIKSolver(self.model)
        self.randomizer = DomainRandomizer(self.model, rand_config)
        self.perturbation: EpisodePerturbation | None = None

        self.torso_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "torso")
        self.imu_quat_adr = int(
            self.model.sensor_adr[
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_quat")
            ]
        )
        self.imu_gyro_adr = int(
            self.model.sensor_adr[
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_gyro")
            ]
        )

        leg_joint_names = [f"{leg}_{part}" for leg in LEG_NAMES for part in ("hip_yaw", "femur_pitch")]
        leg_jids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            for name in leg_joint_names
        ]
        self.leg_qpos_idx = np.array([self.model.jnt_qposadr[j] for j in leg_jids], dtype=np.int32)
        self.leg_dof_idx = np.array([self.model.jnt_dofadr[j] for j in leg_jids], dtype=np.int32)
        self.leg_limits = np.array([self.model.jnt_range[j] for j in leg_jids], dtype=np.float64)

        self.vx_cmd = 1.0
        self.wz_cmd = 0.0
        self.step_count = 0
        self.prev_action = np.zeros(16, dtype=np.float32)
        self.last_targets = np.zeros(16, dtype=np.float64)
        self.err_history: deque[np.ndarray] = deque(maxlen=self.cfg.history_len)
        self._rot_buf = np.zeros(9, dtype=np.float64)

        # obs = gyro(3) + proj_grav(3) + cmd(2) + q_leg(16) + dq_leg(16) + q_tail(4)
        #       + prev_act(16) + err_history(history_len * 16) = 124
        obs_dim = 3 + 3 + 2 + 16 + 16 + 4 + 16 + self.cfg.history_len * 16
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(16,), dtype=np.float32)

    def _get_obs(self) -> np.ndarray:
        quat = self.data.sensordata[self.imu_quat_adr : self.imu_quat_adr + 4]
        gyro = self.data.sensordata[self.imu_gyro_adr : self.imu_gyro_adr + 3]
        mujoco.mju_quat2Mat(self._rot_buf, quat)
        rot = self._rot_buf.reshape(3, 3)
        proj_grav = rot.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)

        q_leg = self.data.qpos[self.leg_qpos_idx]
        dq_leg = 0.1 * self.data.qvel[self.leg_dof_idx]
        q_tail = np.array([self.data.qpos[qi] for qi in self.ik.qpos_idx], dtype=np.float64)
        cmd = np.array([self.vx_cmd, self.wz_cmd], dtype=np.float64)
        hist = np.concatenate(list(self.err_history), axis=0)

        obs = np.concatenate(
            [gyro, proj_grav, cmd, q_leg, dq_leg, q_tail, self.prev_action, hist],
            axis=0,
        )
        return obs.astype(np.float32)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        apply_default_pose(self.model, self.data)
        self.gait.reset()

        if self.enable_randomization:
            self.perturbation = self.randomizer.sample(self.np_random)
            self.randomizer.apply_to_model(self.perturbation)
            self.vx_cmd = float(self.np_random.choice([0.5, 0.8, 1.0, 1.0]))
            self.wz_cmd = float(self.np_random.uniform(-0.5, 0.5))
            if abs(self.wz_cmd) < 0.15:
                self.wz_cmd = 0.0
        else:
            self.perturbation = EpisodePerturbation(
                table_friction=0.9,
                locked_legs=(),
                tail_pose=np.array([0.0, 0.55, 1.35, 1.15], dtype=np.float64),
                tail_payload_n=0.0,
            )
            self.vx_cmd = 1.0
            self.wz_cmd = 0.0

        self.ik.apply(self.data, self.perturbation.tail_pose, gripper_close=GRIPPER_OPEN_CMD)
        mujoco.mj_forward(self.model, self.data)

        self.step_count = 0
        self.prev_action.fill(0.0)
        self.last_targets.fill(0.0)
        self.err_history.clear()
        for _ in range(self.cfg.history_len):
            self.err_history.append(np.zeros(16, dtype=np.float64))

        return self._get_obs(), {"locked_legs": self.perturbation.locked_legs}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        action_arr = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        ctrl_dt = self.cfg.frame_skip * self.model.opt.timestep
        cpg_targets = self.gait.step(ctrl_dt, vx_cmd=self.vx_cmd, wz_cmd=self.wz_cmd)
        targets = cpg_targets + self.cfg.residual_scale * action_arr.astype(np.float64)
        targets = np.clip(targets, self.leg_limits[:, 0], self.leg_limits[:, 1])

        assert self.perturbation is not None
        for leg_idx in self.perturbation.locked_legs:
            targets[2 * leg_idx] = 0.0
            targets[2 * leg_idx + 1] = 0.45

        self.gait.apply(self.data, targets)
        self.ik.apply(self.data, self.perturbation.tail_pose, gripper_close=GRIPPER_OPEN_CMD)

        for _ in range(self.cfg.frame_skip):
            self.randomizer.apply_step_forces(self.data, self.perturbation)
            mujoco.mj_step(self.model, self.data)

        q_leg = self.data.qpos[self.leg_qpos_idx]
        self.err_history.append(targets - q_leg)

        # Compute reward in body frame
        quat = self.data.sensordata[self.imu_quat_adr : self.imu_quat_adr + 4]
        gyro = self.data.sensordata[self.imu_gyro_adr : self.imu_gyro_adr + 3]
        mujoco.mju_quat2Mat(self._rot_buf, quat)
        rot = self._rot_buf.reshape(3, 3)

        torso_vel_world = self.data.cvel[self.torso_id, 3:6]
        vel_body = rot.T @ torso_vel_world
        proj_grav = rot.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)

        vx_target = self.vx_cmd * self.cfg.nominal_vx
        wz_target = self.wz_cmd * self.cfg.nominal_wz
        r_lin = float(np.exp(-15.0 * (vel_body[0] - vx_target) ** 2))
        r_ang = float(np.exp(-4.0 * (gyro[2] - wz_target) ** 2))
        p_lat = -1.4 * float(vel_body[1] ** 2)
        p_ori = -2.0 * float(proj_grav[0] ** 2 + proj_grav[1] ** 2)
        act_weight = 0.015 if self.perturbation.locked_legs else 0.05
        p_act = -act_weight * float(np.sum(action_arr**2))
        p_smooth = -0.05 * float(np.sum((action_arr - self.prev_action) ** 2))
        reward = 0.5 + 1.5 * r_lin + 0.8 * r_ang + p_lat + p_ori + p_act + p_smooth

        self.prev_action = action_arr.copy()
        self.last_targets = targets
        self.step_count += 1

        torso_z = float(self.data.xpos[self.torso_id, 2])
        fallen = torso_z < 0.025 or torso_z > 0.14 or proj_grav[2] > -0.57
        terminated = bool(fallen or not np.all(np.isfinite(self.data.qpos)))
        truncated = bool(self.step_count >= self.cfg.max_episode_steps)

        info = {
            "vx_body": float(vel_body[0]),
            "vy_body": float(vel_body[1]),
            "wz_body": float(gyro[2]),
            "locked_legs": self.perturbation.locked_legs,
        }
        return self._get_obs(), reward, terminated, truncated, info
