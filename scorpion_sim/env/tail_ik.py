"""Damped Least Squares Jacobian IK solver for the 4-DOF scorpion tail."""

import mujoco
import numpy as np

TAIL_JOINT_NAMES: tuple[str, ...] = (
    "tail_yaw",
    "tail_pitch_1",
    "tail_pitch_2",
    "tail_pitch_3",
)
TAIL_ACTUATOR_NAMES: tuple[str, ...] = (
    "act_tail_yaw",
    "act_tail_pitch_1",
    "act_tail_pitch_2",
    "act_tail_pitch_3",
)
DEFAULT_STANDBY_POSE = np.array([0.0, 0.55, 1.35, 1.15], dtype=np.float64)
DEFAULT_CARRY_POSE = np.array([0.0, 0.70, 0.85, 0.85], dtype=np.float64)
GRIPPER_OPEN_CMD = -1.20
GRIPPER_CLOSE_CMD = 2.15


class ElectromagnetController:
    """Simulates a palm-mounted mini electromagnet acting on ferrous bodies."""

    def __init__(self, model: mujoco.MjModel, body_names: tuple[str, ...] = ("metal_plate",)) -> None:
        self.site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "magnet_site")
        self.target_body_ids = [
            bid
            for name in body_names
            if (bid := mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)) >= 0
        ]

    def apply(self, data: mujoco.MjData, enabled: bool) -> None:
        """Apply attractive magnetic force when enabled and within 4 cm of magnet_site."""
        for bid in self.target_body_ids:
            data.xfrc_applied[bid, :] = 0.0
        if not enabled or self.site_id < 0:
            return

        pad_pos = data.site_xpos[self.site_id]
        for bid in self.target_body_ids:
            delta = pad_pos - data.xpos[bid]
            dist = float(np.linalg.norm(delta))
            if 1e-4 < dist < 0.065:
                direction = delta / dist
                pull = min(0.95, 0.06 / (dist * dist + 0.020))
                vel_damp = -0.35 * data.cvel[bid, 3:6]
                data.xfrc_applied[bid, :3] = pull * direction + vel_damp


class TailIKSolver:
    """Computes 4-DOF tail joint angles to reach a 3D world target with tail_tip."""

    def __init__(self, model: mujoco.MjModel, site_name: str = "tail_tip") -> None:
        self.model = model
        self._scratch = mujoco.MjData(model)
        self.tip_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)

        self.joint_ids = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in TAIL_JOINT_NAMES
        ]
        self.qpos_idx = [int(model.jnt_qposadr[jid]) for jid in self.joint_ids]
        self.dof_idx = [int(model.jnt_dofadr[jid]) for jid in self.joint_ids]
        self.limits = np.array([model.jnt_range[jid] for jid in self.joint_ids], dtype=np.float64)
        self.act_ids = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            for name in TAIL_ACTUATOR_NAMES
        ]
        self.gripper_act_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_gripper"
        )
        self._jacp = np.zeros((3, model.nv), dtype=np.float64)

    def solve(
        self,
        live_data: mujoco.MjData,
        target_world: np.ndarray,
        target_pitch: float | None = 2.35,
        max_iters: int = 80,
        damping: float = 0.012,
        step_size: float = 0.5,
        tol_m: float = 0.002,
    ) -> tuple[np.ndarray, float]:
        """Solve IK starting from live_data state without mutating live_data."""
        self._scratch.qpos[:] = live_data.qpos[:]
        pitch_weight = 0.08
        for _ in range(max_iters):
            mujoco.mj_forward(self.model, self._scratch)
            pos_err = target_world - self._scratch.site_xpos[self.tip_site_id]
            err_norm = float(np.linalg.norm(pos_err))
            if err_norm < tol_m and target_pitch is None:
                break

            mujoco.mj_jacSite(self.model, self._scratch, self._jacp, None, self.tip_site_id)
            jac_pos = self._jacp[:, self.dof_idx]

            if target_pitch is not None:
                cur_pitch = sum(float(self._scratch.qpos[qi]) for qi in self.qpos_idx[1:])
                pitch_err = target_pitch - cur_pitch
                if err_norm < tol_m and abs(pitch_err) < 0.05:
                    break
                jac_full = np.vstack([jac_pos, np.array([[0.0, pitch_weight, pitch_weight, pitch_weight]])])
                err_full = np.concatenate([pos_err, [pitch_weight * pitch_err]])
                dq = jac_full.T @ np.linalg.solve(jac_full @ jac_full.T + damping * np.eye(4), err_full)
            else:
                dq = jac_pos.T @ np.linalg.solve(jac_pos @ jac_pos.T + damping * np.eye(3), pos_err)

            for k, qi in enumerate(self.qpos_idx):
                updated = self._scratch.qpos[qi] + step_size * dq[k]
                self._scratch.qpos[qi] = np.clip(updated, self.limits[k, 0], self.limits[k, 1])

        mujoco.mj_forward(self.model, self._scratch)
        final_err = float(np.linalg.norm(target_world - self._scratch.site_xpos[self.tip_site_id]))
        angles = np.array([self._scratch.qpos[qi] for qi in self.qpos_idx], dtype=np.float64)
        return angles, final_err

    def apply(
        self,
        data: mujoco.MjData,
        tail_angles: np.ndarray,
        gripper_close: float = GRIPPER_OPEN_CMD,
    ) -> None:
        """Write 4 tail joint targets and 3-finger tendon command into data.ctrl."""
        for act_id, angle in zip(self.act_ids, tail_angles, strict=True):
            data.ctrl[act_id] = float(angle)
        data.ctrl[self.gripper_act_id] = float(np.clip(gripper_close, -1.95, 2.40))
