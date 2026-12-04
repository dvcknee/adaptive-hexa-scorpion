"""Offscreen MuJoCo renderer to generate showcase GIFs in media/."""

import argparse
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from scorpion_sim.env.baseline_tetrapod import TetrapodGait
from scorpion_sim.env.hybrid_brain import AutonomousBrain
from scorpion_sim.env.tail_ik import GRIPPER_CLOSE_CMD, GRIPPER_OPEN_CMD, TailIKSolver
from scorpion_sim.mujoco_infer import OnnxResidualPolicy
from scorpion_sim.teleop_keyboard import TAIL_BASE_X, compute_auto_pitch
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


def _make_cam(track_id: int, distance: float = 0.65, azimuth: float = 135.0, elevation: float = -24.0) -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = track_id
    cam.distance = distance
    cam.azimuth = azimuth
    cam.elevation = elevation
    return cam


def record_fault_2leg(onnx_path: Path, out_path: Path = Path("media/fault_2leg.gif")) -> Path:
    """Record 3.0s adaptive ONNX walk with 2 diagonal legs (L2, R3) locked."""
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_SCENE_PATH))
    data = mujoco.MjData(model)
    apply_default_pose(model, data)
    mujoco.mj_forward(model, data)

    gait = TetrapodGait(model)
    ik = TailIKSolver(model)
    policy = OnnxResidualPolicy(model, onnx_path)
    torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")
    renderer = mujoco.Renderer(model, height=320, width=480)
    cam = _make_cam(torso_id, distance=0.68, azimuth=135.0, elevation=-25.0)

    frames: list[Image.Image] = []
    for k in range(150):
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
        if k % 2 == 0:
            renderer.update_scene(data, camera=cam)
            frames.append(Image.fromarray(renderer.render()))
    renderer.close()
    return _save_gif(frames, out_path)


def record_uneven_slats(onnx_path: Path, out_path: Path = Path("media/uneven_slats.gif")) -> Path:
    """Record 3.6s walk over 5mm/8mm/10mm desktop slats and raised pad."""
    model = mujoco.MjModel.from_xml_path(str(OBSTACLES_SCENE_PATH))
    data = mujoco.MjData(model)
    apply_default_pose(model, data)
    mujoco.mj_forward(model, data)

    gait = TetrapodGait(model)
    ik = TailIKSolver(model)
    policy = OnnxResidualPolicy(model, onnx_path)
    torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")
    renderer = mujoco.Renderer(model, height=320, width=480)
    cam = _make_cam(torso_id, distance=0.72, azimuth=120.0, elevation=-22.0)

    frames: list[Image.Image] = []
    for k in range(180):
        cpg = gait.step(0.02, vx_cmd=1.0, wz_cmd=0.0)
        res = policy.predict_residual(data, 1.0, 0.0)
        targets = np.clip(cpg + res, policy.leg_limits[:, 0], policy.leg_limits[:, 1])
        gait.apply(data, targets)
        ik.apply(data, TAIL_NEUTRAL, gripper_close=GRIPPER_OPEN_CMD)
        for _ in range(10):
            mujoco.mj_step(model, data)
        policy.record_tracking_error(data, targets)
        if k % 2 == 0:
            renderer.update_scene(data, camera=cam)
            frames.append(Image.fromarray(renderer.render()))
    renderer.close()
    return _save_gif(frames, out_path)


def record_tail_ik_grasp(out_path: Path = Path("media/tail_ik_grasp.gif")) -> Path:
    """Record 3.0s 4-DOF tail IK reaching, grasping, and lifting the 50g target cube."""
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_SCENE_PATH))
    data = mujoco.MjData(model)
    apply_default_pose(model, data)
    mujoco.mj_forward(model, data)

    gait = TetrapodGait(model)
    ik = TailIKSolver(model)
    torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")
    cube_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_cube")
    renderer = mujoco.Renderer(model, height=320, width=480)
    cam = _make_cam(torso_id, distance=0.58, azimuth=115.0, elevation=-20.0)

    tail_cmd = TAIL_NEUTRAL.copy()
    frames: list[Image.Image] = []
    for k in range(150):
        gait.apply(data, np.zeros(16, dtype=np.float64))
        torso_pos = data.xpos[torso_id]
        rot = data.xmat[torso_id].reshape(3, 3)

        if k < 55:
            # Reach down to cube inside front pincer bay
            cube_pos = data.xpos[cube_id].copy()
            cube_pos[2] += 0.015
            desired_tail, _ = ik.solve(data, cube_pos, compute_auto_pitch(0.16, 0.015))
            grip = GRIPPER_OPEN_CMD
        elif k < 85:
            # Close gripper on cube
            cube_pos = data.xpos[cube_id].copy()
            cube_pos[2] += 0.015
            desired_tail, _ = ik.solve(data, cube_pos, compute_auto_pitch(0.16, 0.015))
            grip = GRIPPER_CLOSE_CMD
        else:
            # Lift cube overhead
            local_tgt = np.array([TAIL_BASE_X + 0.14, 0.0, 0.14], dtype=np.float64)
            desired_tail, _ = ik.solve(
                data, torso_pos + rot @ local_tgt, compute_auto_pitch(0.14, 0.14)
            )
            grip = GRIPPER_CLOSE_CMD

        tail_cmd = tail_cmd + np.clip(desired_tail - tail_cmd, -2.2 * 0.02, 2.2 * 0.02)
        ik.apply(data, tail_cmd, gripper_close=grip)
        for _ in range(10):
            mujoco.mj_step(model, data)
        if k % 2 == 0:
            renderer.update_scene(data, camera=cam)
            frames.append(Image.fromarray(renderer.render()))
    renderer.close()
    return _save_gif(frames, out_path)


def record_auto_patrol(onnx_path: Path, out_path: Path = Path("media/auto_patrol.gif")) -> Path:
    """Record 5.0s autonomous cliff-edge patrol starting near tabletop edge."""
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
    cam = _make_cam(torso_id, distance=0.80, azimuth=145.0, elevation=-28.0)

    frames: list[Image.Image] = []
    for k in range(250):
        vx, wz = brain.step(0.02, data)
        cpg = gait.step(0.02, vx_cmd=vx, wz_cmd=wz)
        res = policy.predict_residual(data, vx, wz) if vx > 0.05 else np.zeros(16, dtype=np.float64)
        targets = np.clip(cpg + res, policy.leg_limits[:, 0], policy.leg_limits[:, 1])
        gait.apply(data, targets)
        ik.apply(data, TAIL_NEUTRAL, gripper_close=GRIPPER_OPEN_CMD)
        for _ in range(10):
            mujoco.mj_step(model, data)
        policy.record_tracking_error(data, targets)
        if k % 3 == 0:
            renderer.update_scene(data, camera=cam)
            frames.append(Image.fromarray(renderer.render()))
    renderer.close()
    return _save_gif(frames, out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Record showcase GIFs into media/.")
    parser.add_argument("--all", action="store_true", help="Record all 4 challenge GIFs.")
    args = parser.parse_args()
    onnx = Path("models/scorpion_residual.onnx")

    if args.all:
        record_fault_2leg(onnx)
        record_uneven_slats(onnx)
        record_tail_ik_grasp()
        record_auto_patrol(onnx)
    else:
        record_fault_2leg(onnx)


if __name__ == "__main__":
    main()
