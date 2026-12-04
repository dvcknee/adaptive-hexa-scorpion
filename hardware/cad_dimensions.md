# Phase 2 CAD 3D Dimensions (Extracted from `scorpion.xml`)

All physical dimensions below match the MuJoCo digital twin (`scorpion_sim/xmls/scorpion.xml`) at `1:1` desktop scale (`25-30 cm` footprint).

## 1. Torso & Front Sensor Claws
- **Torso bounding box:** `~18.0 cm` (X) x `6.6 cm` (Y) x `3.0 cm` (Z), nominal standing height `z = 5.6 cm`.
- **Front claw bay:** `claw_left` / `claw_right` mounted at `pos = (+6.8 cm, +-3.6 cm, +0.1 cm)`, leaving an `~11.5 cm` clear bay for grasping cubes/cylinders.
- **`VL53L0X` cliff sensors:** mounted underneath front claws at `x = +15.0 cm`, `y = +-7.2 cm` relative to torso center, pointing straight down (`-Z`).

## 2. 8 Legs (`L1..L4`, `R1..R4`)
- **X-spacing along torso:** `~4.4 cm` between consecutive leg pairs.
- **Coxa length:** `2.0 cm` lateral offset (`hip_yaw` range `[-0.55, +0.55] rad`).
- **Femur + Tibia arch:** femur `~4.7 cm` angled upward, tibia `~5.8 cm` angled down-outward to `1.5 cm` diameter rubber foot sphere (`stance width ~20 cm`).
- **Femur pitch range:** `[-1.10, +0.95] rad`.

## 3. 4-DOF Tail Arm & 3-Finger Gripper
- **Tail base mount:** rear of torso, `tail_yaw` (`[-3.14, +3.14] rad`), `tail_pitch_1` (`[-0.45, +1.95] rad`).
- **Distal pitch joints:** `tail_pitch_2` (`[-0.30, +2.05] rad`), `tail_pitch_3` (`[-1.20, +1.85] rad`).
- **End-effector:** 3-finger Fin-Ray style gripper (`120 deg` spacing) + central `20x15 mm` `5V` electromagnet.
