"""Unclipped actuator torque & RMS audit for Phase 2 servo sizing."""

from pathlib import Path

import mujoco
import numpy as np

from scorpion_sim.env.baseline_tetrapod import TetrapodGait
from scorpion_sim.env.tail_ik import GRIPPER_CLOSE_CMD, GRIPPER_OPEN_CMD, TailIKSolver
from scorpion_sim.mujoco_infer import OnnxResidualPolicy
from scorpion_sim.teleop_keyboard import TAIL_BASE_X, compute_auto_pitch
from scorpion_sim.view_model import DEFAULT_SCENE_PATH, apply_default_pose

TO_KGCM = 10.197


def _run_scenario(
    name: str,
    onnx_path: Path,
    locked_legs: tuple[int, ...] = (),
    tail_reach_100g: bool = False,
    duration_s: float = 2.5,
) -> dict[str, tuple[float, float]]:
    """Run a scenario with widened actuator_forcerange and return (peak, rms) per group."""
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_SCENE_PATH))
    # Remove artificial saturation ceilings so we measure true physical torque demand
    model.actuator_forcerange[:16] = [-2.5, 2.5]
    model.actuator_forcerange[16:18] = [-5.0, 5.0]
    model.actuator_forcerange[18:20] = [-2.5, 2.5]
    model.actuator_forcerange[20] = [-20.0, 20.0]

    data = mujoco.MjData(model)
    apply_default_pose(model, data)
    mujoco.mj_forward(model, data)

    gait = TetrapodGait(model)
    ik = TailIKSolver(model)
    policy = OnnxResidualPolicy(model, onnx_path)
    torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")
    palm_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gripper_palm")

    ctrl_dt = 0.02
    steps = int(duration_s / ctrl_dt)
    tail_cmd = np.array([0.0, 0.18, 0.70, 0.90], dtype=np.float64)

    hip_samples: list[np.ndarray] = []
    femur_samples: list[np.ndarray] = []
    tail_base_samples: list[np.ndarray] = []
    tail_distal_samples: list[np.ndarray] = []
    gripper_samples: list[float] = []

    for step_idx in range(steps):
        cpg = gait.step(ctrl_dt, vx_cmd=1.0, wz_cmd=0.0)
        res = policy.predict_residual(data, 1.0, 0.0)
        targets = np.clip(cpg + res, policy.leg_limits[:, 0], policy.leg_limits[:, 1])
        for idx in locked_legs:
            targets[2 * idx] = 0.0
            targets[2 * idx + 1] = 0.45
        gait.apply(data, targets)

        if tail_reach_100g:
            torso_pos = data.xpos[torso_id]
            rot = data.xmat[torso_id].reshape(3, 3)
            local_tgt = np.array([TAIL_BASE_X + 0.22, 0.0, 0.05], dtype=np.float64)
            desired_tail, _ = ik.solve(
                data, torso_pos + rot @ local_tgt, compute_auto_pitch(0.22, 0.05)
            )
            grip_cmd = GRIPPER_CLOSE_CMD
        else:
            desired_tail = np.array([0.0, 0.18, 0.70, 0.90], dtype=np.float64)
            grip_cmd = GRIPPER_OPEN_CMD

        tail_cmd = tail_cmd + np.clip(desired_tail - tail_cmd, -2.0 * ctrl_dt, 2.0 * ctrl_dt)
        ik.apply(data, tail_cmd, gripper_close=grip_cmd)

        for _ in range(10):
            if tail_reach_100g and palm_id >= 0:
                data.xfrc_applied[palm_id, :] = 0.0
                data.xfrc_applied[palm_id, 2] = -1.0  # 100g payload
            mujoco.mj_step(model, data)
            if step_idx >= 5:  # Skip 0.1s spawn settling transient
                f = np.abs(data.actuator_force)
                hip_samples.append(f[0:16:2].copy())
                femur_samples.append(f[1:16:2].copy())
                tail_base_samples.append(f[16:18].copy())
                tail_distal_samples.append(f[18:20].copy())
                gripper_samples.append(float(f[20]))

        policy.record_tracking_error(data, targets)

    def _stats(arr: list[np.ndarray] | list[float]) -> tuple[float, float]:
        mat = np.asarray(arr, dtype=np.float64)
        return float(np.max(mat)), float(np.sqrt(np.mean(mat * mat)))

    return {
        "name": name,  # type: ignore[dict-item]
        "Leg Hip Yaw": _stats(hip_samples),
        "Leg Femur Pitch": _stats(femur_samples),
        "Tail Base (0-1)": _stats(tail_base_samples),
        "Tail Distal (2-3)": _stats(tail_distal_samples),
        "Gripper (N)": _stats(gripper_samples),
    }


def main() -> None:
    onnx = Path("models/scorpion_residual.onnx")
    scenarios = [
        _run_scenario("Normal 8-leg walk", onnx),
        _run_scenario("2-leg locked (L2, R3)", onnx, locked_legs=(1, 6)),
        _run_scenario("Walk + Tail reach + 100g", onnx, tail_reach_100g=True),
    ]
    for s in scenarios:
        print(f"\n=== {s['name']} ===")
        for k, v in s.items():
            if k == "name":
                continue
            peak, rms = v
            if "Gripper" in k:
                print(f"  {k:18s}: peak={peak:.3f} N | rms={rms:.3f} N")
            else:
                print(
                    f"  {k:18s}: peak={peak:.3f} Nm ({peak * TO_KGCM:.2f} kg.cm)"
                    f" | rms={rms:.3f} Nm ({rms * TO_KGCM:.2f} kg.cm)"
                )


if __name__ == "__main__":
    main()
