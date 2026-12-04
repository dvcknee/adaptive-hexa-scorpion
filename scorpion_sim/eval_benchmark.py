"""Reproducible headless MuJoCo benchmark suite exporting docs/data/locomotion_eval.csv."""

import csv
from pathlib import Path

import mujoco
import numpy as np

from scorpion_sim.env.baseline_tetrapod import TetrapodGait
from scorpion_sim.env.hybrid_brain import AutonomousBrain
from scorpion_sim.env.tail_ik import GRIPPER_OPEN_CMD, TailIKSolver
from scorpion_sim.mujoco_infer import OnnxResidualPolicy
from scorpion_sim.view_model import DEFAULT_SCENE_PATH, apply_default_pose

OBSTACLES_SCENE_PATH = Path(__file__).resolve().parent / "xmls" / "scene_obstacles.xml"


def _eval_walk(
    scenario: str,
    scene_path: Path,
    use_onnx: bool,
    onnx_path: Path,
    locked_legs: tuple[int, ...] = (),
    duration_s: float = 2.5,
) -> dict[str, object]:
    model = mujoco.MjModel.from_xml_path(str(scene_path))
    data = mujoco.MjData(model)
    apply_default_pose(model, data)
    mujoco.mj_forward(model, data)

    gait = TetrapodGait(model)
    ik = TailIKSolver(model)
    policy = OnnxResidualPolicy(model, onnx_path if use_onnx else None)
    torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")
    tail_neutral = np.array([0.0, 0.18, 0.70, 0.90], dtype=np.float64)

    ctrl_dt = 0.02
    steps = int(duration_s / ctrl_dt)
    min_z = 1.0
    for _ in range(steps):
        cpg = gait.step(ctrl_dt, vx_cmd=1.0, wz_cmd=0.0)
        res = policy.predict_residual(data, 1.0, 0.0) if use_onnx else np.zeros(16, dtype=np.float64)
        targets = np.clip(cpg + res, policy.leg_limits[:, 0], policy.leg_limits[:, 1])
        for idx in locked_legs:
            targets[2 * idx] = 0.0
            targets[2 * idx + 1] = 0.45
        gait.apply(data, targets)
        ik.apply(data, tail_neutral, gripper_close=GRIPPER_OPEN_CMD)
        for _ in range(10):
            mujoco.mj_step(model, data)
        policy.record_tracking_error(data, targets)
        min_z = min(min_z, float(data.xpos[torso_id, 2]))

    pos = data.xpos[torso_id]
    return {
        "scenario": scenario,
        "controller": "onnx_residual" if use_onnx else "cpg_baseline",
        "duration_s": round(duration_s, 2),
        "x_m": round(float(pos[0]), 4),
        "y_m": round(float(pos[1]), 4),
        "z_m": round(float(pos[2]), 4),
        "min_z_m": round(min_z, 4),
        "speed_mps": round(float(pos[0]) / duration_s, 4),
        "fell": min_z < 0.02,
    }


def _eval_patrol(onnx_path: Path, duration_s: float = 12.0) -> dict[str, object]:
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_SCENE_PATH))
    data = mujoco.MjData(model)
    apply_default_pose(model, data)
    data.qpos[0] = 0.30  # Start closer to front edge to force cliff interaction
    mujoco.mj_forward(model, data)

    gait = TetrapodGait(model)
    ik = TailIKSolver(model)
    brain = AutonomousBrain()
    brain.bind(model)
    brain.reset(data)
    policy = OnnxResidualPolicy(model, onnx_path)
    torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")
    tail_neutral = np.array([0.0, 0.18, 0.70, 0.90], dtype=np.float64)

    ctrl_dt = 0.02
    steps = int(duration_s / ctrl_dt)
    min_z = 1.0
    retreats = 0
    prev_state = "PATROL"
    for _ in range(steps):
        vx, wz = brain.step(ctrl_dt, data)
        if brain.state != prev_state:
            if brain.state == "RETREAT":
                retreats += 1
            prev_state = brain.state
        cpg = gait.step(ctrl_dt, vx_cmd=vx, wz_cmd=wz)
        res = policy.predict_residual(data, vx, wz) if vx > 0.05 else np.zeros(16, dtype=np.float64)
        targets = np.clip(cpg + res, policy.leg_limits[:, 0], policy.leg_limits[:, 1])
        gait.apply(data, targets)
        ik.apply(data, tail_neutral, gripper_close=GRIPPER_OPEN_CMD)
        for _ in range(10):
            mujoco.mj_step(model, data)
        policy.record_tracking_error(data, targets)
        min_z = min(min_z, float(data.xpos[torso_id, 2]))

    pos = data.xpos[torso_id]
    return {
        "scenario": f"auto_patrol_retreats_{retreats}",
        "controller": "autonomous_brain_onnx",
        "duration_s": round(duration_s, 2),
        "x_m": round(float(pos[0]), 4),
        "y_m": round(float(pos[1]), 4),
        "z_m": round(float(pos[2]), 4),
        "min_z_m": round(min_z, 4),
        "speed_mps": 0.0,
        "fell": min_z < 0.02,
    }


def run_all(
    onnx_path: Path = Path("models/scorpion_residual.onnx"),
    csv_out: Path = Path("docs/data/locomotion_eval.csv"),
) -> list[dict[str, object]]:
    """Run all evaluation scenarios and save results to CSV."""
    rows: list[dict[str, object]] = []
    configs = [
        ("flat_8leg", DEFAULT_SCENE_PATH, (), 2.5),
        ("fault_1leg_L2", DEFAULT_SCENE_PATH, (1,), 2.5),
        ("fault_2leg_L2_R3", DEFAULT_SCENE_PATH, (1, 6), 2.5),
        ("uneven_slats", OBSTACLES_SCENE_PATH, (), 4.0),
    ]
    for name, scene, locked, dur in configs:
        for use_onnx in (False, True):
            rows.append(_eval_walk(name, scene, use_onnx, onnx_path, locked, dur))
    rows.append(_eval_patrol(onnx_path, duration_s=12.0))

    csv_out.parent.mkdir(parents=True, exist_ok=True)
    with csv_out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main() -> None:
    rows = run_all()
    for r in rows:
        print(
            f"{r['scenario']!s:24s} | {r['controller']!s:21s} | "
            f"x={r['x_m']:+.3f} y={r['y_m']:+.3f} min_z={r['min_z_m']:.3f} fell={r['fell']}"
        )


if __name__ == "__main__":
    main()
