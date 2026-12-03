"""Standalone 50 Hz MuJoCo inference runner with ONNX policy & hybrid modes."""

import argparse
import ctypes
import sys
import time
from collections import deque
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
import onnxruntime as ort

from scorpion_sim.env.baseline_tetrapod import LEG_NAMES, TetrapodGait
from scorpion_sim.env.hybrid_brain import (
    AutonomousBrain,
    TorqueMonitor,
    apply_cliff_safety,
)
from scorpion_sim.env.tail_ik import (
    GRIPPER_CLOSE_CMD,
    GRIPPER_OPEN_CMD,
    ElectromagnetController,
    TailIKSolver,
)
from scorpion_sim.teleop_keyboard import (
    TAIL_BASE_X,
    TeleopState,
    apply_drive_inputs,
    apply_tail_aim_inputs,
    compute_auto_pitch,
    handle_key_event,
)
from scorpion_sim.view_model import DEFAULT_SCENE_PATH, apply_default_pose

VK_LEFT = 0x25
VK_UP = 0x26
VK_RIGHT = 0x27
VK_DOWN = 0x28


class OnnxResidualPolicy:
    """Runs 50 Hz ONNX inference matching ScorpionResidualEnv observation layout."""

    def __init__(
        self,
        model: mujoco.MjModel,
        onnx_path: Path | None,
        residual_scale: float = 0.25,
        history_len: int = 4,
    ) -> None:
        self.model = model
        self.residual_scale = residual_scale
        self.history_len = history_len
        self.session: ort.InferenceSession | None = None
        if onnx_path is not None and onnx_path.exists():
            self.session = ort.InferenceSession(
                str(onnx_path), providers=["CPUExecutionProvider"]
            )

        self.imu_quat_adr = int(
            model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_quat")]
        )
        self.imu_gyro_adr = int(
            model.sensor_adr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_gyro")]
        )
        leg_names = [f"{leg}_{part}" for leg in LEG_NAMES for part in ("hip_yaw", "femur_pitch")]
        leg_jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in leg_names]
        self.leg_qpos_idx = np.array([model.jnt_qposadr[j] for j in leg_jids], dtype=np.int32)
        self.leg_dof_idx = np.array([model.jnt_dofadr[j] for j in leg_jids], dtype=np.int32)
        self.leg_limits = np.array([model.jnt_range[j] for j in leg_jids], dtype=np.float64)

        tail_jids = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)
            for n in ("tail_yaw", "tail_pitch_1", "tail_pitch_2", "tail_pitch_3")
        ]
        self.tail_qpos_idx = [int(model.jnt_qposadr[j]) for j in tail_jids]
        self.prev_action = np.zeros(16, dtype=np.float32)
        self.err_history: deque[np.ndarray] = deque(maxlen=history_len)
        for _ in range(history_len):
            self.err_history.append(np.zeros(16, dtype=np.float64))
        self._rot_buf = np.zeros(9, dtype=np.float64)

    def build_obs(
        self,
        data: mujoco.MjData,
        vx_cmd: float,
        wz_cmd: float,
    ) -> np.ndarray:
        """Assemble the 124-dim float32 observation vector."""
        quat = data.sensordata[self.imu_quat_adr : self.imu_quat_adr + 4]
        gyro = data.sensordata[self.imu_gyro_adr : self.imu_gyro_adr + 3]
        mujoco.mju_quat2Mat(self._rot_buf, quat)
        proj_grav = self._rot_buf.reshape(3, 3).T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)

        q_leg = data.qpos[self.leg_qpos_idx]
        dq_leg = 0.1 * data.qvel[self.leg_dof_idx]
        q_tail = np.array([data.qpos[qi] for qi in self.tail_qpos_idx], dtype=np.float64)
        cmd = np.array([vx_cmd, wz_cmd], dtype=np.float64)
        hist = np.concatenate(list(self.err_history), axis=0)
        return np.concatenate(
            [gyro, proj_grav, cmd, q_leg, dq_leg, q_tail, self.prev_action, hist], axis=0
        ).astype(np.float32)

    def predict_residual(self, data: mujoco.MjData, vx_cmd: float, wz_cmd: float) -> np.ndarray:
        """Return 16-dim residual joint offset in radians (zeros if no ONNX loaded)."""
        if self.session is None:
            return np.zeros(16, dtype=np.float64)
        obs = self.build_obs(data, vx_cmd, wz_cmd)[None, :]
        raw = self.session.run(["action"], {"obs": obs})[0][0]
        clipped = np.clip(raw, -1.0, 1.0).astype(np.float32)
        self.prev_action = clipped
        return self.residual_scale * clipped.astype(np.float64)

    def record_tracking_error(self, data: mujoco.MjData, targets: np.ndarray) -> None:
        """Update 4-step joint tracking error history after physics step."""
        self.err_history.append(targets - data.qpos[self.leg_qpos_idx])


def main() -> None:
    """Launch 50 Hz MuJoCo inference viewer with manual/autonomous hybrid mode."""
    parser = argparse.ArgumentParser(description="50 Hz ONNX inference for Adaptive Scorpion.")
    parser.add_argument("--onnx", type=Path, default=Path("models/scorpion_residual.onnx"))
    parser.add_argument("--auto", action="store_true", help="Start in autonomous patrol mode.")
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_path(str(DEFAULT_SCENE_PATH))
    data = mujoco.MjData(model)
    apply_default_pose(model, data)
    mujoco.mj_forward(model, data)

    gait = TetrapodGait(model)
    ik = TailIKSolver(model)
    magnet = ElectromagnetController(model)
    brain = AutonomousBrain()
    brain.bind(model)
    torques = TorqueMonitor()
    policy = OnnxResidualPolicy(model, args.onnx)
    state = TeleopState()

    auto_mode = bool(args.auto)
    b_was_down = False
    torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")
    frame_skip = 10
    ctrl_dt = frame_skip * model.opt.timestep

    mode_str = "ONNX Residual RL" if policy.session is not None else "Tetrapod Baseline (no ONNX)"
    print(
        f"50 Hz Inference Ready [{mode_str}] | Initial Mode: {'AUTO' if auto_mode else 'MANUAL'}\n"
        "  Hold W/S/A/D   : Manual Drive (Cliff safety reflex active)\n"
        "  Hold Arrows/Q/Z: Tail 360-deg Aim & Radius | E: Extend/Retract | G: Grip | M: Magnet\n"
        "  Press B        : Toggle MANUAL / AUTONOMOUS Patrol\n"
        "  Press 1..8     : Toggle Leg Lock Fault"
    )

    with mujoco.viewer.launch_passive(
        model,
        data,
        show_left_ui=False,
        show_right_ui=False,
    ) as viewer:
        while viewer.is_running():
            step_start = time.perf_counter()

            if sys.platform == "win32":
                user32 = ctypes.windll.user32
                apply_drive_inputs(
                    state,
                    forward=bool(user32.GetAsyncKeyState(ord("W")) & 0x8000),
                    backward=bool(user32.GetAsyncKeyState(ord("S")) & 0x8000),
                    left=bool(user32.GetAsyncKeyState(ord("A")) & 0x8000),
                    right=bool(user32.GetAsyncKeyState(ord("D")) & 0x8000),
                )
                apply_tail_aim_inputs(
                    state,
                    dt=ctrl_dt,
                    yaw_left=bool(user32.GetAsyncKeyState(VK_LEFT) & 0x8000),
                    yaw_right=bool(user32.GetAsyncKeyState(VK_RIGHT) & 0x8000),
                    up=bool(user32.GetAsyncKeyState(VK_UP) & 0x8000),
                    down=bool(user32.GetAsyncKeyState(VK_DOWN) & 0x8000),
                    radius_out=bool(user32.GetAsyncKeyState(ord("Q")) & 0x8000),
                    radius_in=bool(user32.GetAsyncKeyState(ord("Z")) & 0x8000),
                )
                for key in ("E", "G", "M", "1", "2", "3", "4", "5", "6", "7", "8"):
                    is_down = bool(user32.GetAsyncKeyState(ord(key)) & 0x8000)
                    if is_down and key not in state._prev_down:
                        handle_key_event(state, ord(key))
                    if is_down:
                        state._prev_down.add(key)
                    else:
                        state._prev_down.discard(key)
                b_down = bool(user32.GetAsyncKeyState(ord("B")) & 0x8000)
                if b_down and not b_was_down:
                    auto_mode = not auto_mode
                    if auto_mode:
                        brain.reset(data)
                    print(f"[Brain] Mode: {'AUTONOMOUS' if auto_mode else 'MANUAL'}")
                b_was_down = b_down

            if auto_mode:
                vx_cmd, wz_cmd = brain.step(ctrl_dt, data)
            else:
                cl, cr = brain.read_cliffs(data)
                vx_cmd, _ = apply_cliff_safety(state.vx_cmd, cl, cr)
                wz_cmd = state.wz_cmd

            if abs(vx_cmd) > 1e-3 or abs(wz_cmd) > 1e-3:
                cpg = gait.step(ctrl_dt, vx_cmd=vx_cmd, wz_cmd=wz_cmd)
                if vx_cmd > 0.05:
                    res = policy.predict_residual(data, vx_cmd, wz_cmd)
                else:
                    res = np.zeros(16, dtype=np.float64)
                targets = np.clip(cpg + res, policy.leg_limits[:, 0], policy.leg_limits[:, 1])
            else:
                targets = np.zeros(16, dtype=np.float64)

            for leg_idx in state.locked_legs:
                targets[2 * leg_idx] = 0.0
                targets[2 * leg_idx + 1] = 0.45
            gait.apply(data, targets)

            # Tail control
            gripper_cmd = GRIPPER_CLOSE_CMD if state.gripper_closed else GRIPPER_OPEN_CMD
            if state.tail_reach:
                torso_pos = data.xpos[torso_id]
                rot = data.xmat[torso_id].reshape(3, 3)
                yaw_q = float(data.qpos[ik.qpos_idx[0]])
                if abs(yaw_q - state.tail_azimuth) > 0.45:
                    desired_tail = np.array([state.tail_azimuth, 0.20, 0.65, 0.90])
                else:
                    min_r = 0.21 if (0.35 < abs(state.tail_azimuth) < 2.55 and state.tail_height < 0.05) else 0.14
                    eff_r = max(min_r, max(min_r, state.tail_radius) - 0.45 * max(0.0, state.tail_height))
                    local_tgt = np.array([
                        TAIL_BASE_X + eff_r * np.cos(state.tail_azimuth),
                        eff_r * np.sin(state.tail_azimuth),
                        state.tail_height,
                    ])
                    desired_tail, _ = ik.solve(
                        data, torso_pos + rot @ local_tgt, compute_auto_pitch(eff_r, state.tail_height)
                    )
            else:
                h_norm = float(np.clip((state.tail_height + 0.04) / 0.24, 0.0, 1.0))
                desired_tail = np.array([state.tail_azimuth, 0.18 - 0.15 * h_norm, 0.70 - 0.30 * h_norm, 0.90])

            max_step = (1.1 if state.gripper_closed else 2.2) * ctrl_dt
            state.tail_cmd = state.tail_cmd + np.clip(desired_tail - state.tail_cmd, -max_step, max_step)
            ik.apply(data, state.tail_cmd, gripper_close=gripper_cmd)

            for _ in range(frame_skip):
                magnet.apply(data, state.magnet_on)
                mujoco.mj_step(model, data)
                torques.update(data.actuator_force)

            policy.record_tracking_error(data, targets)
            viewer.sync()
            elapsed = time.perf_counter() - step_start
            if elapsed < ctrl_dt:
                time.sleep(ctrl_dt - elapsed)

    print("\n" + torques.format_summary())


if __name__ == "__main__":
    main()
