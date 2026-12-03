"""Interactive MuJoCo viewer for the Adaptive Hexa-Scorpion tabletop model."""

import time
from pathlib import Path

import mujoco
import mujoco.viewer

DEFAULT_SCENE_PATH = Path(__file__).resolve().parent / "xmls" / "scene_tabletop.xml"

# Curled scorpion tail arch (yaw, pitch1, pitch2, pitch3, gripper)
DEFAULT_TAIL_CTRL = (0.0, 0.55, 1.35, 1.15, 0.0)


def apply_default_pose(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Set initial actuator targets so the scorpion stands with tail curled."""
    data.ctrl[:] = 0.0
    tail_actuators = (
        "act_tail_yaw",
        "act_tail_pitch_1",
        "act_tail_pitch_2",
        "act_tail_pitch_3",
        "act_gripper",
    )
    for name, target in zip(tail_actuators, DEFAULT_TAIL_CTRL, strict=True):
        act_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        if act_id >= 0:
            data.ctrl[act_id] = target


def main() -> None:
    """Launch the interactive MuJoCo viewer."""
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_SCENE_PATH))
    data = mujoco.MjData(model)
    apply_default_pose(model, data)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            step_start = time.perf_counter()
            mujoco.mj_step(model, data)
            viewer.sync()
            elapsed = time.perf_counter() - step_start
            if elapsed < model.opt.timestep:
                time.sleep(model.opt.timestep - elapsed)


if __name__ == "__main__":
    main()
