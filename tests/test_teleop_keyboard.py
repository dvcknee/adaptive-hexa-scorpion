"""Unit tests for hold-to-move keyboard teleoperation state and leg-lock injection."""

import mujoco
import numpy as np

from scorpion_sim.env.baseline_tetrapod import TetrapodGait
from scorpion_sim.env.tail_ik import TailIKSolver
from scorpion_sim.teleop_keyboard import (
    TeleopState,
    apply_drive_inputs,
    apply_tail_inputs,
    apply_teleop_step,
    handle_key_event,
)
from scorpion_sim.view_model import DEFAULT_SCENE_PATH, apply_default_pose


def test_apply_drive_inputs_hold_and_release() -> None:
    """Verify directional commands are active only while keys are held."""
    state = TeleopState()

    apply_drive_inputs(state, forward=True, backward=False, left=False, right=False)
    assert state.vx_cmd == 1.0
    assert state.wz_cmd == 0.0

    apply_drive_inputs(state, forward=True, backward=False, left=True, right=False)
    assert state.vx_cmd == 1.0
    assert state.wz_cmd > 0.0

    apply_drive_inputs(state, forward=False, backward=False, left=False, right=False)
    assert state.vx_cmd == 0.0
    assert state.wz_cmd == 0.0


def test_handle_key_event_action_toggles() -> None:
    """Verify E/G action toggles and 1..8 leg-lock toggling."""
    state = TeleopState()

    handle_key_event(state, ord("E"))
    assert state.tail_reach is True
    handle_key_event(state, ord("G"))
    assert state.gripper_closed is True

    handle_key_event(state, ord("3"))
    assert 2 in state.locked_legs
    handle_key_event(state, ord("3"))
    assert 2 not in state.locked_legs


def test_apply_teleop_step_respects_idle_leg_lock_and_tail_reach() -> None:
    """Verify idle returns unlocked legs to neutral while preserving locked leg and tail."""
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_SCENE_PATH))
    data = mujoco.MjData(model)
    apply_default_pose(model, data)
    mujoco.mj_forward(model, data)

    gait = TetrapodGait(model)
    ik = TailIKSolver(model)
    state = TeleopState(vx_cmd=0.0, tail_reach=True, gripper_closed=True, locked_legs={1})
    torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")

    apply_teleop_step(model, data, gait, ik, state, torso_id)
    assert np.isclose(data.ctrl[0], 0.0)
    assert np.isclose(data.ctrl[2], 0.0)
    assert np.isclose(data.ctrl[3], 0.45)
    assert np.isclose(data.ctrl[ik.gripper_act_id], 0.030)


def test_apply_tail_inputs_360_steering() -> None:
    """Verify I/K/J/L/U/O steer radius, azimuth across +-pi, and height."""
    state = TeleopState()
    apply_tail_inputs(
        state,
        dt=1.0,
        radial_out=False,
        radial_in=True,
        yaw_left=True,
        yaw_right=False,
        up=True,
        down=False,
    )
    assert state.tail_reach is True
    assert state.tail_azimuth > 1.5
    assert state.tail_radius < 0.256
    assert state.tail_height > -0.036
