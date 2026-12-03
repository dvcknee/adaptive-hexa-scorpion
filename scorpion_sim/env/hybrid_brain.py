"""Hybrid control brain: cliff safety reflex, autonomous patrol, and torque monitor."""

from dataclasses import dataclass, field

import mujoco
import numpy as np

from scorpion_sim.env.baseline_tetrapod import LEG_NAMES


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
    """Simple tabletop patrol and cliff-avoidance state machine."""

    avoid_timer: float = 0.0
    turn_dir: float = 1.0
    patrol_speed: float = 0.85
    cliff_threshold_m: float = 0.085
    _sensor_ids: dict[str, int] = field(default_factory=dict)

    def bind(self, model: mujoco.MjModel) -> None:
        """Cache cliff sensor addresses from MjModel."""
        for name in ("cliff_left", "cliff_right"):
            sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, name)
            self._sensor_ids[name] = int(model.sensor_adr[sid]) if sid >= 0 else -1

    def read_cliffs(self, data: mujoco.MjData) -> tuple[float, float]:
        """Return (cliff_left_m, cliff_right_m)."""
        cl = float(data.sensordata[self._sensor_ids["cliff_left"]])
        cr = float(data.sensordata[self._sensor_ids["cliff_right"]])
        return cl, cr

    def step(self, dt: float, data: mujoco.MjData) -> tuple[float, float]:
        """Compute autonomous (vx_cmd, wz_cmd) with automatic cliff retreat."""
        cl, cr = self.read_cliffs(data)
        left_drop = cl < 0.0 or cl > self.cliff_threshold_m
        right_drop = cr < 0.0 or cr > self.cliff_threshold_m

        if left_drop or right_drop:
            self.avoid_timer = 1.4
            self.turn_dir = -1.0 if left_drop and not right_drop else 1.0

        if self.avoid_timer > 0.0:
            self.avoid_timer = max(0.0, self.avoid_timer - dt)
            if self.avoid_timer > 0.8:
                return -0.75, 0.0
            return 0.0, 0.85 * self.turn_dir

        return self.patrol_speed, 0.0


def format_locked_legs(locked: set[int]) -> list[str]:
    """Return sorted human-readable names of currently locked legs."""
    return [LEG_NAMES[i] for i in sorted(locked)]
