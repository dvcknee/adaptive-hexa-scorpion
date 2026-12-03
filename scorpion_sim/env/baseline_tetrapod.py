"""Classical 8-leg Tetrapod CPG gait generator for Adaptive Scorpion."""

from dataclasses import dataclass

import mujoco
import numpy as np

LEG_NAMES: tuple[str, ...] = ("l1", "l2", "l3", "l4", "r1", "r2", "r3", "r4")
# Alternating 4+4 Tetrapod groups (0 rad vs pi rad)
GROUP_A: frozenset[str] = frozenset({"l1", "r2", "l3", "r4"})


@dataclass
class TetrapodConfig:
    """Parameters for the open-loop Tetrapod CPG baseline."""

    freq_hz: float = 3.0
    hip_amp: float = 0.25
    femur_lift_amp: float = 0.36
    femur_stance_bias: float = -0.02


class TetrapodGait:
    """Generates 16-DOF leg joint targets for an 8-legged scorpion."""

    def __init__(self, model: mujoco.MjModel, config: TetrapodConfig | None = None) -> None:
        self.config = config or TetrapodConfig()
        self.phase: float = 0.0
        self.leg_act_ids: dict[str, tuple[int, int]] = {
            leg: (
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{leg}_hip"),
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{leg}_femur"),
            )
            for leg in LEG_NAMES
        }

    def reset(self) -> None:
        """Reset oscillator phase to zero."""
        self.phase = 0.0

    def step(
        self,
        dt: float,
        vx_cmd: float = 1.0,
        wz_cmd: float = 0.0,
    ) -> np.ndarray:
        """Advance CPG by dt seconds and return 16 leg joint targets."""
        drive = float(np.clip(max(abs(vx_cmd), abs(wz_cmd)), 0.0, 1.0))
        if drive > 1e-3:
            self.phase = (self.phase + 2.0 * np.pi * self.config.freq_hz * dt) % (2.0 * np.pi)

        left_scale = float(np.clip(vx_cmd - wz_cmd, -1.0, 1.0))
        right_scale = float(np.clip(vx_cmd + wz_cmd, -1.0, 1.0))

        targets = np.zeros(16, dtype=np.float64)
        for idx, leg in enumerate(LEG_NAMES):
            leg_phase = self.phase if leg in GROUP_A else (self.phase + np.pi) % (2.0 * np.pi)
            swing = np.sin(leg_phase)
            stride = np.cos(leg_phase)

            side_scale = left_scale if leg.startswith("l") else right_scale
            hip_target = -self.config.hip_amp * side_scale * stride * drive
            if swing > 0.0:
                femur_target = self.config.femur_lift_amp * swing * drive
            else:
                femur_target = self.config.femur_stance_bias

            targets[2 * idx] = hip_target
            targets[2 * idx + 1] = femur_target

        return targets

    def apply(self, data: mujoco.MjData, targets: np.ndarray) -> None:
        """Write 16 leg targets into MuJoCo data.ctrl."""
        for idx, leg in enumerate(LEG_NAMES):
            hip_act, femur_act = self.leg_act_ids[leg]
            data.ctrl[hip_act] = targets[2 * idx]
            data.ctrl[femur_act] = targets[2 * idx + 1]
