"""Hold-to-move keyboard teleoperation with 4-DOF 360-deg tail IK control."""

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
    """Teleoperation command state (WASD drive + 4-DOF tail IK + magnet)."""

    vx_cmd: float = 0.0
    wz_cmd: float = 0.0
    tail_reach: bool = False
    gripper_closed: bool = False
    magnet_on: bool = False
    locked_legs: set[int] = field(default_factory=set)
    tail_cmd: np.ndarray = field(default_factory=lambda: DEFAULT_STANDBY_POSE.copy())
    tail_azimuth: float = 0.0
    tail_radius: float = 0.256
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
    radius_out: bool = False,
    radius_in: bool = False,
) -> None:
    """Steer 360-deg azimuth, height, and radial reach (Q/Z); wrist pitch is automatic."""
    yaw_vel = (0.85 if yaw_left else 0.0) - (0.85 if yaw_right else 0.0)
    z_vel = (0.055 if up else 0.0) - (0.055 if down else 0.0)
    r_vel = (0.10 if radius_out else 0.0) - (0.10 if radius_in else 0.0)

    state.tail_azimuth = float(np.clip(state.tail_azimuth + yaw_vel * dt, -3.14, 3.14))
    state.tail_height = float(np.clip(state.tail_height + z_vel * dt, -0.042, 0.20))
    state.tail_radius = float(np.clip(state.tail_radius + r_vel * dt, 0.13, 0.27))


def compute_auto_pitch(radius: float, height: float) -> float | None:
    """Compute wrist pitch automatically from radial reach and target height."""
    if height >= 0.04:
        return None
    t = float(np.clip((radius - 0.13) / (0.27 - 0.13), 0.0, 1.0))
    return 2.85 - 0.65 * t


def handle_key_event(state: TeleopState, keycode: int) -> None:
    """Handle discrete key-press action toggles (E, G, M, 1..8)."""
    char = chr(keycode).upper() if 32 <= keycode <= 126 else ""
    if char == "E":
        state.tail_reach = not state.tail_reach
        if state.tail_reach and state.tail_radius < 0.14:
            state.tail_radius = 0.256
        print(
            f"[Teleop] Tail Reach: {'EXTENDED' if state.tail_reach else 'STOWED'} "
            f"(yaw={np.degrees(state.tail_azimuth):.0f} deg, "
            f"r={state.tail_radius:.2f} m, z={state.tail_height:+.3f} m)"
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
    """Poll WASD drive, Arrow+QZCV tail control, and E/G/M/1..8 toggles on Windows."""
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
        radius_out=bool(user32.GetAsyncKeyState(ord("Q")) & 0x8000),
        radius_in=bool(user32.GetAsyncKeyState(ord("Z")) & 0x8000),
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
    """Execute one teleop control step with coordinated 4-DOF tail IK."""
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
        yaw_q = float(data.qpos[ik.qpos_idx[0]])
        if abs(yaw_q - state.tail_azimuth) > 0.45:
            # Lift high and align base yaw first to avoid 180-deg IK singularity or leg hits
            desired_tail = np.array([state.tail_azimuth, 0.20, 0.65, 0.90], dtype=np.float64)
        else:
            # Keep radial clearance outside side high-knee legs when lowered
            min_r = 0.21 if (0.35 < abs(state.tail_azimuth) < 2.55 and state.tail_height < 0.05) else 0.14
            base_r = max(min_r, state.tail_radius)
            effective_radius = max(min_r, base_r - 0.45 * max(0.0, state.tail_height))

            # Two-stage clearance: extend high above legs/pincers before descending to target
            tip_local = rot.T @ (data.site_xpos[ik.tip_site_id] - torso_pos)
            cur_r = float(np.hypot(tip_local[0] - TAIL_BASE_X, tip_local[1]))
            if state.tail_height < 0.04 and cur_r < effective_radius - 0.035:
                cmd_height = 0.085
            else:
                cmd_height = state.tail_height

            local_target = np.array(
                [
                    TAIL_BASE_X + effective_radius * np.cos(state.tail_azimuth),
                    effective_radius * np.sin(state.tail_azimuth),
                    cmd_height,
                ],
                dtype=np.float64,
            )
            target_world = torso_pos + rot @ local_target
            pitch_target = compute_auto_pitch(effective_radius, cmd_height)
            desired_tail, _ = ik.solve(data, target_world, target_pitch=pitch_target)
    elif state.gripper_closed:
        # Smooth vertical ramp lift (same 0.055 m/s profile as UP arrow)
        state.tail_height = float(min(0.11, state.tail_height + 0.055 * model.opt.timestep))
        torso_pos = data.xpos[torso_id]
        rot = data.xmat[torso_id].reshape(3, 3)
        effective_radius = max(0.16, state.tail_radius - 0.45 * max(0.0, state.tail_height))
        carry_target = torso_pos + rot @ np.array(
            [
                TAIL_BASE_X + effective_radius * np.cos(state.tail_azimuth),
                effective_radius * np.sin(state.tail_azimuth),
                state.tail_height,
            ],
            dtype=np.float64,
        )
        pitch_target = compute_auto_pitch(effective_radius, state.tail_height)
        desired_tail, _ = ik.solve(data, carry_target, target_pitch=pitch_target)
    else:
        # Upright high stow/aim arch so 360-deg tail_yaw clears all 8 high-knee legs
        h_norm = float(np.clip((state.tail_height + 0.04) / 0.24, 0.0, 1.0))
        desired_tail = np.array(
            [
                state.tail_azimuth,
                0.18 - 0.15 * h_norm,
                0.70 - 0.30 * h_norm,
                0.90,
            ],
            dtype=np.float64,
        )

    max_step = (1.1 if state.gripper_closed else 2.2) * model.opt.timestep
    delta = np.clip(desired_tail - state.tail_cmd, -max_step, max_step)
    state.tail_cmd = state.tail_cmd + delta
    ik.apply(data, state.tail_cmd, gripper_close=gripper_cmd)
    if magnet is not None:
        magnet.apply(data, state.magnet_on)


def main() -> None:
    """Launch MuJoCo viewer with WASD drive + full 4-DOF tail control."""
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
        "  Hold Q / Z     : Extend Out / Pull Closer (Radius 0.13-0.27 m)\n"
        "  Press E        : Extend / Retract Tail toward Aimed Target\n"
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
