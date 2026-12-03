"""Interactive demo of Tetrapod CPG walking followed by Tail IK pick-up."""

import time

import mujoco
import mujoco.viewer
import numpy as np

from scorpion_sim.env.baseline_tetrapod import TetrapodGait
from scorpion_sim.env.tail_ik import (
    DEFAULT_STANDBY_POSE,
    GRIPPER_CLOSE_CMD,
    GRIPPER_OPEN_CMD,
    TailIKSolver,
)
from scorpion_sim.view_model import DEFAULT_SCENE_PATH, apply_default_pose


def run_demo_step(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    gait: TetrapodGait,
    ik: TailIKSolver,
    sim_time: float,
    cube_body_id: int,
    torso_body_id: int,
) -> None:
    """Execute one control step of walk -> hover -> descend -> grasp -> lift."""
    dt = model.opt.timestep
    cube_pos = data.xpos[cube_body_id].copy()
    torso_pos = data.xpos[torso_body_id].copy()
    dist_to_cube = float(np.linalg.norm(cube_pos[:2] - torso_pos[:2]))

    if sim_time < 3.0 and dist_to_cube > 0.165:
        leg_targets = gait.step(dt, vx_cmd=1.0, wz_cmd=0.0)
        gait.apply(data, leg_targets)
        ik.apply(data, DEFAULT_STANDBY_POSE, gripper_close=GRIPPER_OPEN_CMD)
        return

    # Stop walking and hold neutral stance
    gait.apply(data, np.zeros(16))

    if sim_time < 4.5:
        hover_target = cube_pos + np.array([0.005, 0.0, 0.042])
        angles, _ = ik.solve(data, hover_target)
        ik.apply(data, angles, gripper_close=GRIPPER_OPEN_CMD)
    elif sim_time < 6.0:
        grasp_target = cube_pos + np.array([0.003, 0.0, 0.003])
        angles, _ = ik.solve(data, grasp_target)
        ik.apply(data, angles, gripper_close=GRIPPER_OPEN_CMD)
    elif sim_time < 7.5:
        grasp_target = cube_pos + np.array([0.003, 0.0, 0.003])
        angles, _ = ik.solve(data, grasp_target)
        ik.apply(data, angles, gripper_close=GRIPPER_CLOSE_CMD)
    else:
        alpha = min(1.0, (sim_time - 7.5) / 0.8)
        lift_target = np.array([torso_pos[0] + 0.158, torso_pos[1], 0.020 + alpha * 0.052])
        angles, _ = ik.solve(data, lift_target)
        ik.apply(data, angles, gripper_close=GRIPPER_CLOSE_CMD)


def main() -> None:
    """Launch MuJoCo viewer running the baseline Tetrapod + Tail IK sequence."""
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_SCENE_PATH))
    data = mujoco.MjData(model)
    apply_default_pose(model, data)
    mujoco.mj_forward(model, data)

    gait = TetrapodGait(model)
    ik = TailIKSolver(model)
    cube_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_cube")
    torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            step_start = time.perf_counter()
            run_demo_step(model, data, gait, ik, float(data.time), cube_id, torso_id)
            mujoco.mj_step(model, data)
            viewer.sync()
            elapsed = time.perf_counter() - step_start
            if elapsed < model.opt.timestep:
                time.sleep(model.opt.timestep - elapsed)


if __name__ == "__main__":
    main()
