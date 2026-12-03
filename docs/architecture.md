# System Architecture

## Target Morphology (25-30 cm Desktop Scale)
- **Locomotion:** 8 legs x 2 DOF (16 joints: hip yaw + femur pitch).
- **Front Pincers:** 2 fixed sculpted sensor mounts carrying downward cliff sensors and a front camera.
- **Tail Manipulator:** 4-DOF arm (1 base yaw + 3 pitch links) + 1 mini gripper for 30-100g objects.

## Layered Control Pipeline
1. **Physics & Sensors (`scorpion_sim/xmls/`):** MuJoCo MJCF model with realistic servo torque/damping limits, IMU, and cliff distance sensors.
2. **Residual RL Locomotion (`scorpion_sim/env/`):** Tetrapod CPG baseline combined with a PPO residual policy conditioned on tail joint angles and a 4-step history buffer.
3. **Tail Inverse Kinematics (`scorpion_sim/env/`):** Damped Least Squares Jacobian IK (`mj_jacSite`) with self-collision joint limits.
4. **ONNX Verification (`scorpion_sim/`):** Standalone 50 Hz inference loop in MuJoCo for fault-injection testing and peak joint torque extraction.
5. **ROS 2 & Hardware Bridge (`scorpion_runtime/`, `hardware/`):** Phase 2 deployment via ROS 2 Humble (WSL2) and STM32/ESP32 actuator controller.
