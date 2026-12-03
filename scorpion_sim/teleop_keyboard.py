"""Keyboard teleoperation for the Adaptive Scorpion in MuJoCo viewer."""

import time
from dataclasses import dataclass, field

import mujoco
import mujoco.viewer
import numpy as np

from scorpion_sim.env.baseline_tetrapod import LEG_NAMES, TetrapodGait
from scorpion_sim.env.tail_ik import DEFAULT_STANDBY_POSE, TailIKSolver
from scorpion_sim.view_model import DEFAULT_SCENE_PATH, apply_default_pose


@dataclass
class TeleopState:
    """Latched teleoperation commands (ready for keyboard or future gamepad bridge)."""

    vx_cmd: float = 0.0
    wz_cmd: float = 0.0
    tail_reach: bool = False
    gripper_closed: bool = False
    locked_legs: set[int] = field(default_factory=set)


def handle_key_event(state: TeleopState, keycode: int) -> None:
    """Update latched TeleopState from a MuJoCo/GLFW keycode."""
    char = chr(keycode).upper() if 32 <= keycode <= 126 else ""
    if char == "W":
        state.vx_cmd = 1.0
        state.wz_cmd = 0.0
    elif char == "S":
        state.vx_cmd = -1.0
        state.wz_cmd = 0.0
    elif char == "A":
        state.wz_cmd = 0.85
    elif char == "D":
        state.wz_cmd = -0.85
    elif char == "X":
        state.vx_cmd = 0.0
        state.wz_cmd = 0.0
    elif char == "E":
        state.tail_reach = not state.tail_reach
    elif char == "G":
        state.gripper_closed = not state.gripper_closed
    elif char in "12345678":
        leg_idx = int(char) - 1
        if leg_idx in state.locked_legs:
            state.locked_legs.remove(leg_idx)
        else:
            state.locked_legs.add(leg_idx)


def apply_teleop_step(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    gait: TetrapodGait,
    ik: TailIKSolver,
    state: TeleopState,
    torso_id: int,
) -> None:
    """Execute one teleop control step with optional single-leg fault injection."""
    leg_targets = gait.step(model.opt.timestep, vx_cmd=state.vx_cmd, wz_cmd=state.wz_cmd)
    for leg_idx in state.locked_legs:
        leg_targets[2 * leg_idx] = 0.0
        leg_targets[2 * leg_idx + 1] = 0.45
    gait.apply(data, leg_targets)

    gripper_cmd = 0.028 if state.gripper_closed else 0.0
    if state.tail_reach:
        torso_pos = data.xpos[torso_id]
        rot = data.xmat[torso_id].reshape(3, 3)
        target_world = torso_pos + rot @ np.array([0.158, 0.0, -0.036], dtype=np.float64)
        angles, _ = ik.solve(data, target_world)
        ik.apply(data, angles, gripper_close=gripper_cmd)
    else:
        ik.apply(data, DEFAULT_STANDBY_POSE, gripper_close=gripper_cmd)


def main() -> None:
    """Launch MuJoCo viewer with keyboard teleoperation."""
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_SCENE_PATH))
    data = mujoco.MjData(model)
    apply_default_pose(model, data)
    mujoco.mj_forward(model, data)

    gait = TetrapodGait(model)
    ik = TailIKSolver(model)
    state = TeleopState()
    torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")

    print(
        "Keyboard Teleop Controls:\n"
        "  W / S : Forward / Backward\n"
        "  A / D : Turn Left / Turn Right\n"
        "  X     : Stop\n"
        "  E     : Toggle Tail Reach / Standby\n"
        "  G     : Toggle Gripper Close / Open\n"
        "  1..8  : Toggle Leg Lock (" + ", ".join(LEG_NAMES) + ")"
    )

    def on_key(keycode: int) -> None:
        handle_key_event(state, keycode)

    with mujoco.viewer.launch_passive(model, data, key_callback=on_key) as viewer:
        while viewer.is_running():
            step_start = time.perf_counter()
            apply_teleop_step(model, data, gait, ik, state, torso_id)
            mujoco.mj_step(model, data)
            viewer.sync()
            elapsed = time.perf_counter() - step_start
            if elapsed < model.opt.timestep:
                time.sleep(model.opt.timestep - elapsed)


if __name__ == "__main__":
    main()
