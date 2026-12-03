"""Hold-to-move keyboard teleoperation for Adaptive Scorpion in MuJoCo viewer."""

import ctypes
import sys
import time
from dataclasses import dataclass, field

import mujoco
import mujoco.viewer
import numpy as np

from scorpion_sim.env.baseline_tetrapod import LEG_NAMES, TetrapodGait
from scorpion_sim.env.tail_ik import (
    DEFAULT_CARRY_POSE,
    DEFAULT_STANDBY_POSE,
    TailIKSolver,
)
from scorpion_sim.view_model import DEFAULT_SCENE_PATH, apply_default_pose

ACTION_KEYS: tuple[str, ...] = ("E", "G", "1", "2", "3", "4", "5", "6", "7", "8")


@dataclass
class TeleopState:
    """Teleoperation command state (hold-to-move drive + discrete action toggles)."""

    vx_cmd: float = 0.0
    wz_cmd: float = 0.0
    tail_reach: bool = False
    gripper_closed: bool = False
    locked_legs: set[int] = field(default_factory=set)
    tail_cmd: np.ndarray = field(default_factory=lambda: DEFAULT_STANDBY_POSE.copy())
    _prev_down: set[str] = field(default_factory=set)


def apply_drive_inputs(
    state: TeleopState,
    forward: bool,
    backward: bool,
    left: bool,
    right: bool,
) -> None:
    """Compute instantaneous drive velocities from held directional keys."""
    state.vx_cmd = (1.0 if forward else 0.0) - (1.0 if backward else 0.0)
    state.wz_cmd = (0.85 if left else 0.0) - (0.85 if right else 0.0)


def handle_key_event(state: TeleopState, keycode: int) -> None:
    """Handle discrete key-press action toggles (E, G, 1..8)."""
    char = chr(keycode).upper() if 32 <= keycode <= 126 else ""
    if char == "E":
        state.tail_reach = not state.tail_reach
        print(f"[Teleop] Tail Reach: {'ON' if state.tail_reach else 'STANDBY'}")
    elif char == "G":
        state.gripper_closed = not state.gripper_closed
        print(f"[Teleop] Gripper: {'CLOSED' if state.gripper_closed else 'OPEN'}")
    elif char in "12345678":
        leg_idx = int(char) - 1
        if leg_idx in state.locked_legs:
            state.locked_legs.remove(leg_idx)
        else:
            state.locked_legs.add(leg_idx)
        locked_names = [LEG_NAMES[i] for i in sorted(state.locked_legs)]
        print(f"[Teleop] Locked legs: {locked_names}")


def poll_windows_keys(state: TeleopState) -> None:
    """Poll W/S/A/D hold state and E/G/1..8 rising edges on Windows."""
    if sys.platform != "win32":
        return
    user32 = ctypes.windll.user32
    apply_drive_inputs(
        state,
        forward=bool(user32.GetAsyncKeyState(ord("W")) & 0x8000),
        backward=bool(user32.GetAsyncKeyState(ord("S")) & 0x8000),
        left=bool(user32.GetAsyncKeyState(ord("A")) & 0x8000),
        right=bool(user32.GetAsyncKeyState(ord("D")) & 0x8000),
    )
    for key in ACTION_KEYS:
        is_down = bool(user32.GetAsyncKeyState(ord(key)) & 0x8000)
        if is_down and key not in state._prev_down:
            handle_key_event(state, ord(key))
        if is_down:
            state._prev_down.add(key)
        else:
            state._prev_down.discard(key)


def apply_teleop_step(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    gait: TetrapodGait,
    ik: TailIKSolver,
    state: TeleopState,
    torso_id: int,
) -> None:
    """Execute one teleop control step; returns legs to neutral when idle."""
    if abs(state.vx_cmd) > 1e-3 or abs(state.wz_cmd) > 1e-3:
        leg_targets = gait.step(model.opt.timestep, vx_cmd=state.vx_cmd, wz_cmd=state.wz_cmd)
    else:
        leg_targets = np.zeros(16, dtype=np.float64)

    for leg_idx in state.locked_legs:
        leg_targets[2 * leg_idx] = 0.0
        leg_targets[2 * leg_idx + 1] = 0.45
    gait.apply(data, leg_targets)

    gripper_cmd = 0.030 if state.gripper_closed else 0.0
    if state.tail_reach:
        torso_pos = data.xpos[torso_id]
        rot = data.xmat[torso_id].reshape(3, 3)
        target_world = torso_pos + rot @ np.array([0.158, 0.0, -0.036], dtype=np.float64)
        desired_tail, _ = ik.solve(data, target_world)
    elif state.gripper_closed:
        desired_tail = DEFAULT_CARRY_POSE
    else:
        desired_tail = DEFAULT_STANDBY_POSE

    max_step = 2.0 * model.opt.timestep
    delta = np.clip(desired_tail - state.tail_cmd, -max_step, max_step)
    state.tail_cmd = state.tail_cmd + delta
    ik.apply(data, state.tail_cmd, gripper_close=gripper_cmd)


def main() -> None:
    """Launch MuJoCo viewer with hold-to-move keyboard teleoperation."""
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_SCENE_PATH))
    data = mujoco.MjData(model)
    apply_default_pose(model, data)
    mujoco.mj_forward(model, data)

    gait = TetrapodGait(model)
    ik = TailIKSolver(model)
    state = TeleopState()
    torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")

    print(
        "Keyboard Teleop Controls (Hold-to-Move):\n"
        "  Hold W / S : Forward / Backward (release to stop)\n"
        "  Hold A / D : Turn Left / Turn Right (release to stop)\n"
        "  Press E    : Toggle Tail Reach / Standby\n"
        "  Press G    : Toggle Gripper Close / Open\n"
        "  Press 1..8 : Toggle Leg Lock (" + ", ".join(LEG_NAMES) + ")\n"
        "  Tab / Shift+Tab : Toggle Left / Right UI panels"
    )

    with mujoco.viewer.launch_passive(
        model,
        data,
        show_left_ui=False,
        show_right_ui=False,
    ) as viewer:
        while viewer.is_running():
            step_start = time.perf_counter()
            poll_windows_keys(state)
            apply_teleop_step(model, data, gait, ik, state, torso_id)
            mujoco.mj_step(model, data)
            viewer.sync()
            elapsed = time.perf_counter() - step_start
            if elapsed < model.opt.timestep:
                time.sleep(model.opt.timestep - elapsed)


if __name__ == "__main__":
    main()
