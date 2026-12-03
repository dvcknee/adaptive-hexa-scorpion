"""Domain and fault randomization for fault-tolerant Residual RL training."""

from dataclasses import dataclass

import mujoco
import numpy as np


@dataclass
class RandomizationConfig:
    """Bounds for physics, tail payload, and leg-lock fault randomization."""

    friction_min: float = 0.45
    friction_max: float = 1.25
    max_locked_legs: int = 2
    fault_prob: float = 0.65
    max_tail_payload_n: float = 1.0


@dataclass
class EpisodePerturbation:
    """Sampled per-episode perturbations applied to MuJoCo simulation."""

    table_friction: float
    locked_legs: tuple[int, ...]
    tail_pose: np.ndarray
    tail_payload_n: float


class DomainRandomizer:
    """Samples friction, tail postures/loads, and leg-lock faults each episode."""

    def __init__(
        self,
        model: mujoco.MjModel,
        config: RandomizationConfig | None = None,
    ) -> None:
        self.model = model
        self.config = config or RandomizationConfig()
        self.table_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "tabletop")
        self.palm_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gripper_palm")

    def sample(self, rng: np.random.Generator) -> EpisodePerturbation:
        """Sample a new set of friction, leg faults, and tail load perturbations."""
        friction = float(rng.uniform(self.config.friction_min, self.config.friction_max))

        locked: list[int] = []
        if rng.random() < self.config.fault_prob and self.config.max_locked_legs > 0:
            n_lock = int(rng.integers(1, self.config.max_locked_legs + 1))
            locked = sorted(rng.choice(8, size=n_lock, replace=False).tolist())

        tail_pose = np.array(
            [
                rng.uniform(-1.5, 1.5),
                rng.uniform(0.25, 1.15),
                rng.uniform(0.55, 1.35),
                rng.uniform(0.45, 1.20),
            ],
            dtype=np.float64,
        )
        payload_n = float(rng.uniform(0.0, self.config.max_tail_payload_n))
        return EpisodePerturbation(
            table_friction=friction,
            locked_legs=tuple(locked),
            tail_pose=tail_pose,
            tail_payload_n=payload_n,
        )

    def apply_to_model(self, pert: EpisodePerturbation) -> None:
        """Update tabletop sliding friction in MjModel."""
        if self.table_geom_id >= 0:
            self.model.geom_friction[self.table_geom_id, 0] = pert.table_friction

    def apply_step_forces(self, data: mujoco.MjData, pert: EpisodePerturbation) -> None:
        """Apply simulated 0-100g payload gravity force on the gripper palm."""
        if self.palm_body_id >= 0:
            data.xfrc_applied[self.palm_body_id, :] = 0.0
            data.xfrc_applied[self.palm_body_id, 2] = -pert.tail_payload_n
