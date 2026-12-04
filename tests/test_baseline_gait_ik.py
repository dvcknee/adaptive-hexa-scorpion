"""Integration tests for Tetrapod CPG walking and Tail IK manipulation."""

import mujoco
import numpy as np

from scorpion_sim.env.baseline_tetrapod import TetrapodGait
from scorpion_sim.env.tail_ik import (
    DEFAULT_STANDBY_POSE,
    GRIPPER_CLOSE_CMD,
    GRIPPER_OPEN_CMD,
    TailIKSolver,
)
from scorpion_sim.view_model import DEFAULT_SCENE_PATH, apply_default_pose


def test_tetrapod_gait_walks_forward_stably() -> None:
    """Verify the 8-leg Tetrapod CPG walks forward without falling or NaNs."""
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_SCENE_PATH))
    data = mujoco.MjData(model)
    apply_default_pose(model, data)
    mujoco.mj_forward(model, data)

    gait = TetrapodGait(model)
    ik = TailIKSolver(model)
    torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")

    start_x = float(data.xpos[torso_id, 0])
    steps = int(2.5 / model.opt.timestep)
    for _ in range(steps):
        leg_targets = gait.step(model.opt.timestep, vx_cmd=1.0, wz_cmd=0.0)
        gait.apply(data, leg_targets)
        ik.apply(data, DEFAULT_STANDBY_POSE, gripper_close=0.0)
        mujoco.mj_step(model, data)

    assert np.all(np.isfinite(data.qpos))
    end_x = float(data.xpos[torso_id, 0])
    end_z = float(data.xpos[torso_id, 2])
    assert end_x - start_x > 0.25
    assert 0.030 < end_z < 0.085


def test_tail_ik_converges_and_respects_limits() -> None:
    """Verify TailIKSolver reaches the pincer bay target within 5 mm."""
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_SCENE_PATH))
    data = mujoco.MjData(model)
    apply_default_pose(model, data)
    mujoco.mj_forward(model, data)

    ik = TailIKSolver(model)
    for target in (
        np.array([0.155, 0.0, 0.024], dtype=np.float64),
        np.array([-0.098, 0.22, 0.030], dtype=np.float64),
        np.array([-0.30, 0.06, 0.030], dtype=np.float64),
    ):
        angles, err = ik.solve(data, target)
        assert err < 0.005
        for k in range(4):
            assert ik.limits[k, 0] - 1e-6 <= angles[k] <= ik.limits[k, 1] + 1e-6


def test_tail_ik_grasps_and_lifts_50g_cube() -> None:
    """Verify the tail reaches, grasps, and lifts the 50g target cube off the table."""
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_SCENE_PATH))
    data = mujoco.MjData(model)
    apply_default_pose(model, data)
    mujoco.mj_forward(model, data)

    ik = TailIKSolver(model)
    cube_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_cube")
    torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")
    dt = model.opt.timestep

    def run_phase(duration_s: float, target_fn, gripper_cmd: float) -> None:
        for _ in range(int(duration_s / dt)):
            angles, _ = ik.solve(data, target_fn())
            ik.apply(data, angles, gripper_close=gripper_cmd)
            mujoco.mj_step(model, data)

    cube_init = data.xpos[cube_id].copy()
    run_phase(1.0, lambda: cube_init + np.array([0.0, 0.0, 0.055]), GRIPPER_OPEN_CMD)
    run_phase(1.0, lambda: cube_init + np.array([0.0, 0.0, 0.008]), GRIPPER_OPEN_CMD)
    run_phase(0.6, lambda: cube_init + np.array([0.0, 0.0, 0.008]), GRIPPER_CLOSE_CMD)

    lift_steps = int(1.5 / dt)
    ramp_steps = int(0.8 / dt)
    for k in range(lift_steps):
        alpha = min(1.0, k / ramp_steps)
        target = np.array([cube_init[0], 0.0, 0.024 + alpha * 0.052])
        angles, _ = ik.solve(data, target)
        ik.apply(data, angles, gripper_close=GRIPPER_CLOSE_CMD)
        mujoco.mj_step(model, data)

    cube_z = float(data.xpos[cube_id, 2])
    torso_z = float(data.xpos[torso_id, 2])
    assert cube_z > 0.032
    assert 0.030 < torso_z < 0.085


def test_tail_ik_grasps_and_lifts_60g_cylinder() -> None:
    """Verify the tail reaches to the side, grasps, and lifts the 60g cylinder."""
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_SCENE_PATH))
    data = mujoco.MjData(model)
    apply_default_pose(model, data)
    mujoco.mj_forward(model, data)

    ik = TailIKSolver(model)
    cyl_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "large_cylinder")
    c0 = data.xpos[cyl_id].copy()
    dt = model.opt.timestep
    tail_cmd = np.array([0.0, 0.18, 0.70, 0.90], dtype=np.float64)

    for k in range(2600):
        if k < 900:
            tgt = c0 + np.array([0.0, 0.0, 0.075])
            grip = GRIPPER_OPEN_CMD
        elif k < 1400:
            tgt = c0 + np.array([0.0, 0.0, 0.015])
            grip = GRIPPER_OPEN_CMD
        elif k < 1800:
            tgt = c0 + np.array([0.0, 0.0, 0.015])
            grip = GRIPPER_CLOSE_CMD
        else:
            alpha = min(1.0, (k - 1800) / 500.0)
            tgt = c0 + np.array([0.0, 0.0, 0.015 + alpha * 0.075])
            grip = GRIPPER_CLOSE_CMD
        des, _ = ik.solve(data, tgt)
        tail_cmd = tail_cmd + np.clip(des - tail_cmd, -2.2 * dt, 2.2 * dt)
        ik.apply(data, tail_cmd, gripper_close=grip)
        mujoco.mj_step(model, data)

    assert float(data.xpos[cyl_id, 2]) > 0.080
