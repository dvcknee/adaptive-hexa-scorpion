"""Hybrid control brain: cliff safety reflex, autonomous patrol, and torque monitor."""

import math
from dataclasses import dataclass, field

import mujoco
import numpy as np

from scorpion_sim.env.baseline_tetrapod import LEG_NAMES


def _quat_to_yaw(quat: np.ndarray) -> float:
    """Extract yaw angle (rad) from a MuJoCo (w, x, y, z) quaternion."""
    w, x, y, z = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def _wrap_angle(angle: float) -> float:
    """Wrap angle to [-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


def apply_cliff_safety(
    vx_cmd: float,
    cliff_left: float,
    cliff_right: float,
    threshold_m: float = 0.085,
) -> tuple[float, bool]:
    """Block forward motion if either front claw sensor detects a tabletop drop-off."""
    left_drop = cliff_left < 0.0 or cliff_left > threshold_m
    right_drop = cliff_right < 0.0 or cliff_right > threshold_m
    cliff_triggered = left_drop or right_drop
    if cliff_triggered and vx_cmd > 0.0:
        return 0.0, True
    return vx_cmd, cliff_triggered


@dataclass
class TorqueMonitor:
    """Tracks peak actuator torques (Nm) across simulation for Phase 2 servo sizing."""

    max_leg_hip_nm: float = 0.0
    max_leg_femur_nm: float = 0.0
    max_tail_base_nm: float = 0.0
    max_tail_distal_nm: float = 0.0
    max_gripper_n: float = 0.0

    def update(self, actuator_force: np.ndarray) -> None:
        """Record peak absolute forces/torques from MuJoCo data.actuator_force."""
        leg_forces = np.abs(actuator_force[:16])
        self.max_leg_hip_nm = max(self.max_leg_hip_nm, float(np.max(leg_forces[0::2])))
        self.max_leg_femur_nm = max(self.max_leg_femur_nm, float(np.max(leg_forces[1::2])))
        self.max_tail_base_nm = max(self.max_tail_base_nm, float(np.max(np.abs(actuator_force[16:18]))))
        self.max_tail_distal_nm = max(
            self.max_tail_distal_nm, float(np.max(np.abs(actuator_force[18:20])))
        )
        self.max_gripper_n = max(self.max_gripper_n, float(abs(actuator_force[20])))

    def format_summary(self) -> str:
        """Return human-readable peak torque summary in Nm and kg.cm."""
        to_kgcm = 10.197
        return (
            "Peak Actuator Torques (Phase 2 Sizing):\n"
            f"  Leg Hip Yaw    : {self.max_leg_hip_nm:.3f} Nm ({self.max_leg_hip_nm * to_kgcm:.2f} kg.cm)\n"
            f"  Leg Femur Pitch: {self.max_leg_femur_nm:.3f} Nm ({self.max_leg_femur_nm * to_kgcm:.2f} kg.cm)\n"
            f"  Tail Base (0-1): {self.max_tail_base_nm:.3f} Nm ({self.max_tail_base_nm * to_kgcm:.2f} kg.cm)\n"
            f"  Tail Distal(2-3): {self.max_tail_distal_nm:.3f} Nm ({self.max_tail_distal_nm * to_kgcm:.2f} kg.cm)\n"
            f"  Gripper Tendon : {self.max_gripper_n:.2f} N"
        )


@dataclass
class AutonomousBrain:
    """Tabletop patrol state machine with cliff retreat, yaw turn, and stall recovery."""

    patrol_speed: float = 0.85
    retreat_speed: float = -0.85
    turn_speed: float = 0.90
    cliff_threshold_m: float = 0.075
    turn_target_rad: float = 1.45
    min_retreat_s: float = 0.65
    max_retreat_s: float = 1.40
    max_turn_s: float = 1.80
    stall_window_s: float = 1.60
    stall_min_dist_m: float = 0.04
    heading_kp: float = 1.2
    heading_deadband_rad: float = 0.03

    state: str = "PATROL"
    state_timer: float = 0.0
    turn_dir: float = 1.0
    _cliff_streak: int = 0
    _turn_start_yaw: float = 0.0
    _target_yaw: float | None = None
    _stall_timer: float = 0.0
    _stall_anchor_xy: np.ndarray | None = None
    _vx_cmd: float = 0.0
    _wz_cmd: float = 0.0
    _torso_id: int = -1
    _sensor_ids: dict[str, int] = field(default_factory=dict)

    def bind(self, model: mujoco.MjModel) -> None:
        """Cache cliff sensor addresses from MjModel."""
        for name in ("cliff_left", "cliff_right", "imu_quat"):
            sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, name)
            self._sensor_ids[name] = int(model.sensor_adr[sid]) if sid >= 0 else -1

        self._torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")

    def reset(self, data: mujoco.MjData | None = None) -> None:
        """Reset patrol state machine cleanly when entering autonomous mode."""
        self.state = "PATROL"
        self.state_timer = 0.0
        self._cliff_streak = 0
        self._stall_timer = 0.0
        self._vx_cmd = 0.0
        self._wz_cmd = 0.0
        if data is not None:
            self._target_yaw = self._read_yaw(data)
            self._stall_anchor_xy = self._read_xy(data)
        else:
            self._target_yaw = None
            self._stall_anchor_xy = None

    def read_cliffs(self, data: mujoco.MjData) -> tuple[float, float]:
        """Return (cliff_left_m, cliff_right_m)."""
        cl = float(data.sensordata[self._sensor_ids["cliff_left"]])
        cr = float(data.sensordata[self._sensor_ids["cliff_right"]])
        return cl, cr

    def _read_yaw(self, data: mujoco.MjData) -> float:
        adr = self._sensor_ids.get("imu_quat", -1)
        if adr < 0:
            return 0.0
        return _quat_to_yaw(data.sensordata[adr : adr + 4])

    def _read_xy(self, data: mujoco.MjData) -> np.ndarray:
        if self._torso_id < 0:
            return np.zeros(2, dtype=np.float64)
        return data.xpos[self._torso_id][:2].copy()

    def _start_retreat(self, left_drop: bool, right_drop: bool) -> None:
        self.state = "RETREAT"
        self.state_timer = 0.0
        self._cliff_streak = 0
        self._stall_timer = 0.0
        # Emergency brake: never keep positive forward velocity over a cliff edge.
        self._vx_cmd = min(self._vx_cmd, 0.0)
        self._wz_cmd = 0.0
        if left_drop and not right_drop:
            self.turn_dir = -1.0
        elif right_drop and not left_drop:
            self.turn_dir = 1.0
        else:
            self.turn_dir *= -1.0

    def step(self, dt: float, data: mujoco.MjData) -> tuple[float, float]:
        """Compute smoothed autonomous (vx_cmd, wz_cmd) with cliff & stall recovery."""
        cl, cr = self.read_cliffs(data)
        left_drop = cl < 0.0 or cl > self.cliff_threshold_m
        right_drop = cr < 0.0 or cr > self.cliff_threshold_m
        yaw = self._read_yaw(data)
        xy = self._read_xy(data)

        if self._target_yaw is None:
            self._target_yaw = yaw
        if self._stall_anchor_xy is None:
            self._stall_anchor_xy = xy

        self.state_timer += dt

        if self.state == "PATROL":
            if left_drop or right_drop:
                self._cliff_streak += 1
                immediate = cl < 0.0 or cr < 0.0
                if immediate or self._cliff_streak >= 2:
                    self._start_retreat(left_drop, right_drop)
            else:
                self._cliff_streak = 0

            if self.state == "PATROL":
                self._stall_timer += dt
                if self._stall_timer >= self.stall_window_s:
                    moved = float(np.linalg.norm(xy - self._stall_anchor_xy))
                    self._stall_timer = 0.0
                    self._stall_anchor_xy = xy
                    if moved < self.stall_min_dist_m:
                        self._start_retreat(False, False)

        elif self.state == "RETREAT":
            safe = not left_drop and not right_drop
            if (safe and self.state_timer >= self.min_retreat_s) or (
                self.state_timer >= self.max_retreat_s
            ):
                self.state = "TURN"
                self.state_timer = 0.0
                self._turn_start_yaw = yaw

        elif self.state == "TURN":
            turned = abs(_wrap_angle(yaw - self._turn_start_yaw))
            if turned >= self.turn_target_rad or self.state_timer >= self.max_turn_s:
                self.state = "PATROL"
                self.state_timer = 0.0
                self._target_yaw = yaw
                self._stall_timer = 0.0
                self._stall_anchor_xy = xy

        if self.state == "RETREAT":
            target_vx, target_wz = self.retreat_speed, 0.0
        elif self.state == "TURN":
            target_vx, target_wz = 0.0, self.turn_speed * self.turn_dir
        else:
            target_vx = self.patrol_speed
            yaw_err = _wrap_angle(self._target_yaw - yaw)
            if abs(yaw_err) <= self.heading_deadband_rad:
                target_wz = 0.0
            else:
                target_wz = float(np.clip(self.heading_kp * yaw_err, -0.55, 0.55))

        max_dvx = 3.5 * dt
        max_dwz = 4.0 * dt
        self._vx_cmd += float(np.clip(target_vx - self._vx_cmd, -max_dvx, max_dvx))
        self._wz_cmd += float(np.clip(target_wz - self._wz_cmd, -max_dwz, max_dwz))
        return self._vx_cmd, self._wz_cmd


def format_locked_legs(locked: set[int]) -> list[str]:
    """Return sorted human-readable names of currently locked legs."""
    return [LEG_NAMES[i] for i in sorted(locked)]
