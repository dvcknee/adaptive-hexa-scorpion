"""Unit tests for hold-to-move drive, Arrow-key tail aim, and E reach toggle."""

import mujoco
import numpy as np

from scorpion_sim.env.baseline_tetrapod import TetrapodGait
from scorpion_sim.env.tail_ik import (
    GRIPPER_CLOSE_CMD,
    ElectromagnetController,
    TailIKSolver,
)
from scorpion_sim.teleop_keyboard import (
    TeleopState,
    apply_drive_inputs,
    apply_tail_aim_inputs,
    apply_teleop_step,
    compute_auto_pitch,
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
    handle_key_event(state, ord("M"))
    assert state.magnet_on is True

    handle_key_event(state, ord("3"))
    assert 2 in state.locked_legs
    handle_key_event(state, ord("3"))
    assert 2 not in state.locked_legs


def test_apply_tail_aim_inputs_updates_yaw_and_height_without_reaching() -> None:
    """Verify Arrow keys + Q/Z update tail parameters and auto-pitch adapts to radius."""
    state = TeleopState()
    apply_tail_aim_inputs(
        state,
        dt=1.0,
        yaw_left=True,
        yaw_right=False,
        up=True,
        down=False,
        radius_out=False,
        radius_in=True,
    )
    assert state.tail_reach is False
    assert state.tail_azimuth > 0.7
    assert state.tail_height > -0.036
    assert state.tail_radius < 0.256
    assert compute_auto_pitch(0.14, 0.0) > compute_auto_pitch(0.26, 0.0)
    assert compute_auto_pitch(0.20, 0.08) is None


def test_apply_teleop_step_aims_and_extends_along_azimuth() -> None:
    """Verify stowed tail follows aimed yaw and E extends toward aimed azimuth."""
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_SCENE_PATH))
    data = mujoco.MjData(model)
    apply_default_pose(model, data)
    mujoco.mj_forward(model, data)

    gait = TetrapodGait(model)
    ik = TailIKSolver(model)
    state = TeleopState(tail_azimuth=1.2, tail_reach=False, gripper_closed=True, locked_legs={1})
    torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")

    apply_teleop_step(model, data, gait, ik, state, torso_id)
    assert np.isclose(data.ctrl[0], 0.0)
    assert np.isclose(data.ctrl[2], 0.0)
    assert np.isclose(data.ctrl[3], 0.45)
    assert np.isclose(data.ctrl[ik.gripper_act_id], GRIPPER_CLOSE_CMD)
    assert state.tail_cmd[0] > 0.0


def test_teleop_grab_and_e_retract_lifts_50g_cube() -> None:
    """Verify E -> G -> E retract lifts the 50g cube smoothly without dropping."""
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_SCENE_PATH))
    data = mujoco.MjData(model)
    apply_default_pose(model, data)
    mujoco.mj_forward(model, data)

    gait = TetrapodGait(model)
    ik = TailIKSolver(model)
    state = TeleopState(tail_reach=True)
    torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")
    cube_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_cube")

    for _ in range(750):
        apply_teleop_step(model, data, gait, ik, state, torso_id)
        mujoco.mj_step(model, data)

    state.gripper_closed = True
    for _ in range(400):
        apply_teleop_step(model, data, gait, ik, state, torso_id)
        mujoco.mj_step(model, data)

    state.tail_reach = False
    for _ in range(1200):
        apply_teleop_step(model, data, gait, ik, state, torso_id)
        mujoco.mj_step(model, data)

    assert float(data.xpos[cube_id, 2]) > 0.080


def test_electromagnet_picks_up_rear_metal_plate() -> None:
    """Verify M electromagnet attracts and lifts the flat metal plate behind the scorpion."""
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_SCENE_PATH))
    data = mujoco.MjData(model)
    apply_default_pose(model, data)
    mujoco.mj_forward(model, data)

    gait = TetrapodGait(model)
    ik = TailIKSolver(model)
    magnet = ElectromagnetController(model)
    state = TeleopState(tail_azimuth=3.14, tail_reach=True)
    torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")
    metal_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "metal_plate")

    for _ in range(1400):
        apply_teleop_step(model, data, gait, ik, state, torso_id, magnet=magnet)
        mujoco.mj_step(model, data)

    state.magnet_on = True
    for _ in range(300):
        apply_teleop_step(model, data, gait, ik, state, torso_id, magnet=magnet)
        mujoco.mj_step(model, data)

    state.tail_height = 0.08
    for _ in range(800):
        apply_teleop_step(model, data, gait, ik, state, torso_id, magnet=magnet)
        mujoco.mj_step(model, data)

    assert float(data.xpos[metal_id, 2]) > 0.060
