"""Offscreen MuJoCo renderer to generate media/hero_scorpion.gif."""

import argparse
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from scorpion_sim.env.baseline_tetrapod import TetrapodGait
from scorpion_sim.env.tail_ik import GRIPPER_OPEN_CMD, TailIKSolver
from scorpion_sim.mujoco_infer import OnnxResidualPolicy
from scorpion_sim.teleop_keyboard import TAIL_BASE_X, compute_auto_pitch
from scorpion_sim.view_model import DEFAULT_SCENE_PATH, apply_default_pose


def record_hero_gif(
    out_path: Path = Path("media/hero_scorpion.gif"),
    onnx_path: Path = Path("models/scorpion_residual.onnx"),
    width: int = 640,
    height: int = 420,
) -> Path:
    """Render a 4.5s adaptive locomotion + tail IK showcase GIF."""
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_SCENE_PATH))
    data = mujoco.MjData(model)
    apply_default_pose(model, data)
    mujoco.mj_forward(model, data)

    gait = TetrapodGait(model)
    ik = TailIKSolver(model)
    policy = OnnxResidualPolicy(model, onnx_path)
    torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")
    renderer = mujoco.Renderer(model, height=height, width=width)

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = torso_id
    cam.distance = 0.68
    cam.azimuth = 135.0
    cam.elevation = -24.0

    ctrl_dt = 0.02
    frames: list[Image.Image] = []
    tail_cmd = np.array([0.0, 0.18, 0.70, 0.90], dtype=np.float64)

    # 225 steps at 50 Hz = 4.5s; capture every 2nd step (25 fps -> 20 fps GIF)
    for step_idx in range(225):
        vx_cmd = 1.0
        cpg = gait.step(ctrl_dt, vx_cmd=vx_cmd, wz_cmd=0.0)
        res = policy.predict_residual(data, vx_cmd, 0.0)
        targets = np.clip(cpg + res, policy.leg_limits[:, 0], policy.leg_limits[:, 1])

        # Inject 2-leg lock fault (L2=1, R3=6) after 1.8s
        if step_idx >= 90:
            for leg_idx in (1, 6):
                targets[2 * leg_idx] = 0.0
                targets[2 * leg_idx + 1] = 0.45

        gait.apply(data, targets)

        if step_idx >= 110:
            torso_pos = data.xpos[torso_id]
            rot = data.xmat[torso_id].reshape(3, 3)
            local_tgt = np.array([TAIL_BASE_X + 0.22, 0.0, 0.06], dtype=np.float64)
            desired_tail, _ = ik.solve(
                data, torso_pos + rot @ local_tgt, compute_auto_pitch(0.22, 0.06)
            )
        else:
            desired_tail = np.array([0.0, 0.18, 0.70, 0.90], dtype=np.float64)

        tail_cmd = tail_cmd + np.clip(desired_tail - tail_cmd, -2.0 * ctrl_dt, 2.0 * ctrl_dt)
        ik.apply(data, tail_cmd, gripper_close=GRIPPER_OPEN_CMD)

        for _ in range(10):
            mujoco.mj_step(model, data)
        policy.record_tracking_error(data, targets)

        if step_idx % 2 == 0:
            renderer.update_scene(data, camera=cam)
            rgb = renderer.render()
            frames.append(Image.fromarray(rgb))

    renderer.close()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=50,
        loop=0,
        optimize=True,
    )
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Record media/hero_scorpion.gif.")
    parser.add_argument("--out", type=Path, default=Path("media/hero_scorpion.gif"))
    args = parser.parse_args()
    out = record_hero_gif(out_path=args.out)
    print(f"Saved {out} ({out.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
