"""Physics and contract tests for the Adaptive Hexa-Scorpion MJCF model."""

from pathlib import Path

import mujoco
import numpy as np

from scorpion_sim.view_model import apply_default_pose

SCENE_PATH = Path(__file__).resolve().parents[1] / "scorpion_sim" / "xmls" / "scene_tabletop.xml"


def test_mjcf_loads_expected_contract() -> None:
    """Verify actuator, sensor, and site counts match the 8-leg + 4-DOF tail spec."""
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    assert model.nu == 21  # 16 leg servos + 4 tail joints + 1 gripper
    assert model.nsensor == 5  # imu_quat, imu_gyro, imu_acc, cliff_left, cliff_right
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tail_tip") >= 0
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "front_cam") >= 0


def test_standing_stability_10_seconds() -> None:
    """Simulate 10 seconds on the tabletop and verify no NaNs, collapse, or cliff misread."""
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    data = mujoco.MjData(model)
    apply_default_pose(model, data)

    steps = int(10.0 / model.opt.timestep)
    for _ in range(steps):
        mujoco.mj_step(model, data)

    assert np.all(np.isfinite(data.qpos))
    assert np.all(np.isfinite(data.qvel))

    torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")
    torso_z = float(data.xpos[torso_id, 2])
    assert 0.028 < torso_z < 0.085

    cliff_l_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "cliff_left")
    cliff_r_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "cliff_right")
    cliff_l = float(data.sensordata[model.sensor_adr[cliff_l_id]])
    cliff_r = float(data.sensordata[model.sensor_adr[cliff_r_id]])
    assert 0.01 < cliff_l < 0.12
    assert 0.01 < cliff_r < 0.12
