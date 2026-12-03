"""Hold-to-move keyboard teleoperation with Arrow-key Aim, E Reach, and Magnet."""

import ctypes
import sys
import time
from dataclasses import dataclass, field

import mujoco
import mujoco.viewer
import numpy as np

from scorpion_sim.env.baseline_tetrapod import LEG_NAMES, TetrapodGait
from scorpion_sim.env.tail_ik import (
    DEFAULT_STANDBY_POSE,
    GRIPPER_CLOSE_CMD,
    GRIPPER_OPEN_CMD,
    ElectromagnetController,
    TailIKSolver,
)
from scorpion_sim.view_model import DEFAULT_SCENE_PATH, apply_default_pose

ACTION_KEYS: tuple[str, ...] = ("E", "G", "M", "1", "2", "3", "4", "5", "6", "7", "8")
TAIL_BASE_X = -0.098
VK_LEFT = 0x25
VK_UP = 0x26
VK_RIGHT = 0x27
VK_DOWN = 0x28


@dataclass
class TeleopState:
    """Teleoperation command state (WASD drive + Arrow aim + E reach + Magnet)."""

    vx_cmd: float = 0.0
    wz_cmd: float = 0.0
    tail_reach: bool = False
    gripper_closed: bool = False
    magnet_on: bool = False
    locked_legs: set[int] = field(default_factory=set)
    tail_cmd: np.ndarray = field(default_factory=lambda: DEFAULT_STANDBY_POSE.copy())
    tail_azimuth: float = 0.0
    tail_height: float = -0.036
    _prev_down: set[str] = field(default_factory=set)


def apply_drive_inputs(
    state: TeleopState,
    forward: bool,
    backward: bool,
    left: bool,
    right: bool,
) -> None:
    """Compute instantaneous drive velocities from held W/S/A/D keys."""
    state.vx_cmd = (1.0 if forward else 0.0) - (1.0 if backward else 0.0)
    state.wz_cmd = (0.85 if left else 0.0) - (0.85 if right else 0.0)


def apply_tail_aim_inputs(
    state: TeleopState,
    dt: float,
    yaw_left: bool,
    yaw_right: bool,
    up: bool,
    down: bool,
) -> None:
    """Aim 360-deg tail azimuth (Left/Right arrows) and target height (Up/Down arrows)."""
    yaw_vel = (0.85 if yaw_left else 0.0) - (0.85 if yaw_right else 0.0)
    z_vel = (0.055 if up else 0.0) - (0.055 if down else 0.0)

    state.tail_azimuth = float(np.clip(state.tail_azimuth + yaw_vel * dt, -3.14, 3.14))
    state.tail_height = float(np.clip(state.tail_height + z_vel * dt, -0.038, 0.20))


def handle_key_event(state: TeleopState, keycode: int) -> None:
    """Handle discrete key-press action toggles (E, G, M, 1..8)."""
    char = chr(keycode).upper() if 32 <= keycode <= 126 else ""
    if char == "E":
        state.tail_reach = not state.tail_reach
        print(
            f"[Teleop] Tail Reach: {'EXTENDED' if state.tail_reach else 'STOWED'} "
            f"(yaw={np.degrees(state.tail_azimuth):.0f} deg, z={state.tail_height:+.3f} m)"
        )
    elif char == "G":
        state.gripper_closed = not state.gripper_closed
        print(f"[Teleop] 3-Finger Gripper: {'CLOSED' if state.gripper_closed else 'OPEN'}")
    elif char == "M":
        state.magnet_on = not state.magnet_on
        print(f"[Teleop] Electromagnet: {'ON' if state.magnet_on else 'OFF'}")
    elif char in "12345678":
        leg_idx = int(char) - 1
        if leg_idx in state.locked_legs:
            state.locked_legs.remove(leg_idx)
        else:
            state.locked_legs.add(leg_idx)
        locked_names = [LEG_NAMES[i] for i in sorted(state.locked_legs)]
        print(f"[Teleop] Locked legs: {locked_names}")


def poll_windows_keys(state: TeleopState, dt: float) -> None:
    """Poll WASD drive, Arrow-key tail aim, and E/G/M/1..8 toggles on Windows."""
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
    apply_tail_aim_inputs(
        state,
        dt=dt,
        yaw_left=bool(user32.GetAsyncKeyState(VK_LEFT) & 0x8000),
        yaw_right=bool(user32.GetAsyncKeyState(VK_RIGHT) & 0x8000),
        up=bool(user32.GetAsyncKeyState(VK_UP) & 0x8000),
        down=bool(user32.GetAsyncKeyState(VK_DOWN) & 0x8000),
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
    magnet: ElectromagnetController | None = None,
) -> None:
    """Execute one teleop control step with 3-finger Fin-Ray + electromagnet."""
    if abs(state.vx_cmd) > 1e-3 or abs(state.wz_cmd) > 1e-3:
        leg_targets = gait.step(model.opt.timestep, vx_cmd=state.vx_cmd, wz_cmd=state.wz_cmd)
    else:
        leg_targets = np.zeros(16, dtype=np.float64)

    for leg_idx in state.locked_legs:
        leg_targets[2 * leg_idx] = 0.0
        leg_targets[2 * leg_idx + 1] = 0.45
    gait.apply(data, leg_targets)

    gripper_cmd = GRIPPER_CLOSE_CMD if state.gripper_closed else GRIPPER_OPEN_CMD
    if state.tail_reach:
        torso_pos = data.xpos[torso_id]
        rot = data.xmat[torso_id].reshape(3, 3)
        reach_radius = 0.256 - 0.45 * max(0.0, state.tail_height)
        local_target = np.array(
            [
                TAIL_BASE_X + reach_radius * np.cos(state.tail_azimuth),
                reach_radius * np.sin(state.tail_azimuth),
                state.tail_height,
            ],
            dtype=np.float64,
        )
        target_world = torso_pos + rot @ local_target
        pitch_target = 2.35 if state.tail_height < 0.04 else None
        desired_tail, _ = ik.solve(data, target_world, target_pitch=pitch_target)
    else:
        height_offset = np.clip(state.tail_height, -0.04, 0.20)
        desired_tail = np.array(
            [
                state.tail_azimuth,
                0.55 - 1.5 * height_offset,
                0.75,
                0.80,
            ],
            dtype=np.float64,
        )

    max_step = 2.2 * model.opt.timestep
    delta = np.clip(desired_tail - state.tail_cmd, -max_step, max_step)
    state.tail_cmd = state.tail_cmd + delta
    ik.apply(data, state.tail_cmd, gripper_close=gripper_cmd)
    if magnet is not None:
        magnet.apply(data, state.magnet_on)


def main() -> None:
    """Launch MuJoCo viewer with WASD drive, Arrow tail aim, E reach, G grip, M magnet."""
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_SCENE_PATH))
    data = mujoco.MjData(model)
    apply_default_pose(model, data)
    mujoco.mj_forward(model, data)

    gait = TetrapodGait(model)
    ik = TailIKSolver(model)
    magnet = ElectromagnetController(model)
    state = TeleopState()
    torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")

    print(
        "Keyboard Teleop Controls:\n"
        "  Hold W / S     : Forward / Backward (release to stop)\n"
        "  Hold A / D     : Turn Left / Turn Right (release to stop)\n"
        "  Hold Left/Right: Aim Tail 360-deg Left / Right\n"
        "  Hold Up/Down   : Aim Tail Height Up / Down\n"
        "  Press E        : Extend / Retract Tail toward Aimed Direction\n"
        "  Press G        : Toggle 3-Finger Fin-Ray Gripper Close / Open\n"
        "  Press M        : Toggle Center Electromagnet ON / OFF\n"
        "  Press 1..8     : Toggle Leg Lock (" + ", ".join(LEG_NAMES) + ")\n"
        "  Tab / Shift+Tab: Toggle Left / Right UI panels"
    )

    with mujoco.viewer.launch_passive(
        model,
        data,
        show_left_ui=False,
        show_right_ui=False,
    ) as viewer:
        while viewer.is_running():
            step_start = time.perf_counter()
            poll_windows_keys(state, model.opt.timestep)
            apply_teleop_step(model, data, gait, ik, state, torso_id, magnet=magnet)
            mujoco.mj_step(model, data)
            viewer.sync()
            elapsed = time.perf_counter() - step_start
            if elapsed < model.opt.timestep:
                time.sleep(model.opt.timestep - elapsed)


if __name__ == "__main__":
    main()
