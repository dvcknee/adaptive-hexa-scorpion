"""Offscreen MuJoCo renderer to generate verified showcase GIFs in media/."""

import argparse
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from scorpion_sim.env.baseline_tetrapod import TetrapodGait
from scorpion_sim.env.hybrid_brain import AutonomousBrain
from scorpion_sim.env.tail_ik import (
    GRIPPER_OPEN_CMD,
    ElectromagnetController,
    TailIKSolver,
)
from scorpion_sim.mujoco_infer import OnnxResidualPolicy
from scorpion_sim.teleop_keyboard import TeleopState, apply_teleop_step
from scorpion_sim.view_model import DEFAULT_SCENE_PATH, apply_default_pose

OBSTACLES_SCENE_PATH = Path(__file__).resolve().parent / "xmls" / "scene_obstacles.xml"
TAIL_NEUTRAL = np.array([0.0, 0.18, 0.70, 0.90], dtype=np.float64)


def _save_gif(frames: list[Image.Image], out_path: Path, duration_ms: int = 50) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    print(f"Saved {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")
    return out_path


def _make_cam(
    track_id: int,
    distance: float = 0.65,
    azimuth: float = 135.0,
    elevation: float = -24.0,
) -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = track_id
    cam.distance = distance
    cam.azimuth = azimuth
    cam.elevation = elevation
    return cam


def record_hero_walk(
    onnx_path: Path, out_path: Path = Path("media/hero_scorpion.gif")
) -> Path:
    """Record a crisp 3.6s 8-leg ONNX hero walk staying upright and centered."""
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_SCENE_PATH))
    data = mujoco.MjData(model)
    apply_default_pose(model, data)
    data.qpos[0] = -0.28
    mujoco.mj_forward(model, data)

    gait = TetrapodGait(model)
    ik = TailIKSolver(model)
    policy = OnnxResidualPolicy(model, onnx_path)
    torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")
    renderer = mujoco.Renderer(model, height=380, width=600)
    cam = _make_cam(torso_id, distance=0.66, azimuth=135.0, elevation=-22.0)

    frames: list[Image.Image] = []
    min_z = 1.0
    for k in range(180):
        cpg = gait.step(0.02, vx_cmd=1.0, wz_cmd=0.0)
        res = policy.predict_residual(data, 1.0, 0.0)
        targets = np.clip(cpg + res, policy.leg_limits[:, 0], policy.leg_limits[:, 1])
        gait.apply(data, targets)
        ik.apply(data, TAIL_NEUTRAL, gripper_close=GRIPPER_OPEN_CMD)
        for _ in range(10):
            mujoco.mj_step(model, data)
        policy.record_tracking_error(data, targets)
        min_z = min(min_z, float(data.xpos[torso_id, 2]))
        if k % 2 == 0:
            renderer.update_scene(data, camera=cam)
            frames.append(Image.fromarray(renderer.render()))
    renderer.close()

    pos = data.xpos[torso_id]
    assert float(pos[0]) - (-0.28) > 0.40, f"Hero walk too short: x={pos[0]:.3f}"
    assert abs(float(pos[1])) < 0.06, f"Hero walk drifted: y={pos[1]:.3f}"
    assert min_z > 0.050, f"Hero walk dropped too low: min_z={min_z:.3f}"
    return _save_gif(frames, out_path, duration_ms=40)


def record_fault_2leg(onnx_path: Path, out_path: Path = Path("media/fault_2leg.gif")) -> Path:
    """Record 4.0s adaptive ONNX walk with 2 diagonal legs (L2, R3) locked."""
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_SCENE_PATH))
    data = mujoco.MjData(model)
    apply_default_pose(model, data)
    data.qpos[0] = -0.25
    mujoco.mj_forward(model, data)

    gait = TetrapodGait(model)
    ik = TailIKSolver(model)
    policy = OnnxResidualPolicy(model, onnx_path)
    torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")
    renderer = mujoco.Renderer(model, height=320, width=480)
    cam = _make_cam(torso_id, distance=0.68, azimuth=135.0, elevation=-25.0)

    frames: list[Image.Image] = []
    min_z = 1.0
    for k in range(180):
        cpg = gait.step(0.02, vx_cmd=1.0, wz_cmd=0.0)
        res = policy.predict_residual(data, 1.0, 0.0)
        targets = np.clip(cpg + res, policy.leg_limits[:, 0], policy.leg_limits[:, 1])
        for idx in (1, 6):
            targets[2 * idx] = 0.0
            targets[2 * idx + 1] = 0.45
        gait.apply(data, targets)
        ik.apply(data, TAIL_NEUTRAL, gripper_close=GRIPPER_OPEN_CMD)
        for _ in range(10):
            mujoco.mj_step(model, data)
        policy.record_tracking_error(data, targets)
        min_z = min(min_z, float(data.xpos[torso_id, 2]))
        if k % 2 == 0:
            renderer.update_scene(data, camera=cam)
            frames.append(Image.fromarray(renderer.render()))
    renderer.close()

    pos = data.xpos[torso_id]
    dist_x = float(pos[0]) - (-0.25)
    assert dist_x > 0.45, f"2-leg fault walk did not advance enough: dx={dist_x:.3f}"
    assert abs(pos[1]) < 0.08, f"2-leg fault walk drifted too far: y={pos[1]:.3f}"
    assert min_z > 0.04, f"2-leg fault walk collapsed: min_z={min_z:.3f}"
    return _save_gif(frames, out_path)


def record_uneven_slats(onnx_path: Path, out_path: Path = Path("media/uneven_slats.gif")) -> Path:
    """Record 4.8s straight walk over elevated bridge, asymmetric roll bumps, and ramp."""
    model = mujoco.MjModel.from_xml_path(str(OBSTACLES_SCENE_PATH))
    data = mujoco.MjData(model)
    apply_default_pose(model, data)
    mujoco.mj_forward(model, data)

    gait = TetrapodGait(model)
    ik = TailIKSolver(model)
    policy = OnnxResidualPolicy(model, onnx_path)
    torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")
    renderer = mujoco.Renderer(model, height=320, width=480)
    cam = _make_cam(torso_id, distance=0.72, azimuth=135.0, elevation=-22.0)

    frames: list[Image.Image] = []
    min_z = 1.0
    for k in range(200):
        cpg = gait.step(0.02, vx_cmd=1.0, wz_cmd=0.0)
        res = policy.predict_residual(data, 1.0, 0.0)
        targets = np.clip(cpg + res, policy.leg_limits[:, 0], policy.leg_limits[:, 1])
        gait.apply(data, targets)
        ik.apply(data, TAIL_NEUTRAL, gripper_close=GRIPPER_OPEN_CMD)
        for _ in range(10):
            mujoco.mj_step(model, data)
        policy.record_tracking_error(data, targets)
        min_z = min(min_z, float(data.xpos[torso_id, 2]))
        if k % 2 == 0:
            renderer.update_scene(data, camera=cam)
            frames.append(Image.fromarray(renderer.render()))
    renderer.close()

    pos = data.xpos[torso_id]
    assert pos[0] > 0.42, f"Hard obstacle walk did not cross bridge: x={pos[0]:.3f}"
    assert abs(pos[1]) < 0.12, f"Hard obstacle walk drifted off course: y={pos[1]:.3f}"
    assert min_z > 0.04, f"Hard obstacle walk tipped/collapsed: min_z={min_z:.3f}"
    return _save_gif(frames, out_path, duration_ms=40)


def record_tail_ik_grasp(out_path: Path = Path("media/tail_ik_grasp.gif")) -> Path:
    """Record verified E -> G -> E retract sequence lifting the 50g target cube."""
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_SCENE_PATH))
    data = mujoco.MjData(model)
    apply_default_pose(model, data)
    mujoco.mj_forward(model, data)

    gait = TetrapodGait(model)
    ik = TailIKSolver(model)
    state = TeleopState(tail_reach=True)
    torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")
    cube_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_cube")
    renderer = mujoco.Renderer(model, height=320, width=480)
    cam = _make_cam(torso_id, distance=0.56, azimuth=115.0, elevation=-22.0)

    frames: list[Image.Image] = []
    for k in range(2350):
        if k == 750:
            state.gripper_closed = True
        elif k == 1150:
            state.tail_reach = False
        apply_teleop_step(model, data, gait, ik, state, torso_id)
        mujoco.mj_step(model, data)
        if k % 30 == 0:
            renderer.update_scene(data, camera=cam)
            frames.append(Image.fromarray(renderer.render()))
    renderer.close()

    cube_z = float(data.xpos[cube_id, 2])
    assert cube_z > 0.080, f"50g cube was not lifted successfully: z={cube_z:.3f}"
    return _save_gif(frames, out_path)


def record_tail_cylinder_grasp(
    out_path: Path = Path("media/tail_cylinder_grasp.gif"),
) -> Path:
    """Record verified side-reach 4-DOF tail IK grasping and lifting the 60g cylinder."""
    from scorpion_sim.env.tail_ik import GRIPPER_CLOSE_CMD

    model = mujoco.MjModel.from_xml_path(str(DEFAULT_SCENE_PATH))
    data = mujoco.MjData(model)
    apply_default_pose(model, data)
    mujoco.mj_forward(model, data)

    gait = TetrapodGait(model)
    ik = TailIKSolver(model)
    torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")
    cyl_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "large_cylinder")
    c0 = data.xpos[cyl_id].copy()
    dt = model.opt.timestep
    tail_cmd = TAIL_NEUTRAL.copy()
    renderer = mujoco.Renderer(model, height=320, width=480)
    cam = _make_cam(torso_id, distance=0.58, azimuth=-125.0, elevation=-22.0)

    frames: list[Image.Image] = []
    for k in range(2600):
        gait.apply(data, np.zeros(16, dtype=np.float64))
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
        if k % 32 == 0:
            renderer.update_scene(data, camera=cam)
            frames.append(Image.fromarray(renderer.render()))
    renderer.close()

    cyl_z = float(data.xpos[cyl_id, 2])
    assert cyl_z > 0.080, f"60g cylinder was not lifted successfully: z={cyl_z:.3f}"
    return _save_gif(frames, out_path)


def record_tail_magnet_pickup(out_path: Path = Path("media/tail_magnet_pickup.gif")) -> Path:
    """Record verified rear electromagnet sequence picking up the steel plate."""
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
    renderer = mujoco.Renderer(model, height=320, width=480)
    cam = _make_cam(torso_id, distance=0.62, azimuth=-45.0, elevation=-24.0)

    frames: list[Image.Image] = []
    for k in range(2500):
        if k == 1400:
            state.magnet_on = True
        elif k == 1700:
            state.tail_height = 0.08
        apply_teleop_step(model, data, gait, ik, state, torso_id, magnet=magnet)
        mujoco.mj_step(model, data)
        if k % 32 == 0:
            renderer.update_scene(data, camera=cam)
            frames.append(Image.fromarray(renderer.render()))
    renderer.close()

    metal_z = float(data.xpos[metal_id, 2])
    assert metal_z > 0.060, f"Metal plate was not lifted by electromagnet: z={metal_z:.3f}"
    return _save_gif(frames, out_path)


def record_auto_patrol(onnx_path: Path, out_path: Path = Path("media/auto_patrol.gif")) -> Path:
    """Record 6.0s autonomous cliff-edge patrol retreating and turning away from drop-off."""
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_SCENE_PATH))
    data = mujoco.MjData(model)
    apply_default_pose(model, data)
    data.qpos[0] = 0.34
    mujoco.mj_forward(model, data)

    gait = TetrapodGait(model)
    ik = TailIKSolver(model)
    brain = AutonomousBrain()
    brain.bind(model)
    brain.reset(data)
    policy = OnnxResidualPolicy(model, onnx_path)
    torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")
    renderer = mujoco.Renderer(model, height=320, width=480)
    cam = _make_cam(torso_id, distance=0.82, azimuth=145.0, elevation=-28.0)

    frames: list[Image.Image] = []
    min_z = 1.0
    retreats = 0
    prev_state = "PATROL"
    for k in range(300):
        vx, wz = brain.step(0.02, data)
        if brain.state != prev_state:
            if brain.state == "RETREAT":
                retreats += 1
            prev_state = brain.state
        cpg = gait.step(0.02, vx_cmd=vx, wz_cmd=wz)
        res = policy.predict_residual(data, vx, wz) if vx > 0.05 else np.zeros(16, dtype=np.float64)
        targets = np.clip(cpg + res, policy.leg_limits[:, 0], policy.leg_limits[:, 1])
        gait.apply(data, targets)
        ik.apply(data, TAIL_NEUTRAL, gripper_close=GRIPPER_OPEN_CMD)
        for _ in range(10):
            mujoco.mj_step(model, data)
        policy.record_tracking_error(data, targets)
        min_z = min(min_z, float(data.xpos[torso_id, 2]))
        if k % 3 == 0:
            renderer.update_scene(data, camera=cam)
            frames.append(Image.fromarray(renderer.render()))
    renderer.close()

    assert retreats >= 1, f"Patrol never triggered cliff retreat (retreats={retreats})"
    assert min_z > 0.04, f"Patrol fell off tabletop: min_z={min_z:.3f}"
    return _save_gif(frames, out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Record verified showcase GIFs into media/.")
    parser.add_argument("--all", action="store_true", help="Record all 5 verified GIFs.")
    args = parser.parse_args()
    onnx = Path("models/scorpion_residual.onnx")

    if args.all:
        record_hero_walk(onnx)
        record_fault_2leg(onnx)
        record_uneven_slats(onnx)
        record_auto_patrol(onnx)
        record_tail_ik_grasp()
        record_tail_cylinder_grasp()
        record_tail_magnet_pickup()
    else:
        record_fault_2leg(onnx)


if __name__ == "__main__":
    main()
