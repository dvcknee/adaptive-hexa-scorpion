# Phase 2 Printable 3D CAD Parts (`hardware/cad/`)

All `.STL` files in `hardware/cad/stl/` are generated parametrically in **millimeters (`1:1` scale)** from `hardware/cad/generate_stl.py` (`+0.20 mm` FDM hole/pocket clearance) to match `scorpion_sim/xmls/scorpion.xml` and `hardware/cad_dimensions.md`.

## 1. Part Manifest & Print Quantities

| File | Qty Needed | Filament | Slicer Settings | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| `torso_chassis.stl` | `1x` | `PETG` / `PLA+` | `0.20 mm`, `4` walls, `35%` gyroid | `180 x 66 mm` main frame, `8` hip servo bays (`44 mm` pitch), `PCA9685` M3 mounts |
| `leg_coxa_bracket.stl` | `8x` | `PETG` | `0.20 mm`, `4` walls, `40%` infill | `20 mm` offset U-bracket (`hip_yaw` horn -> `femur_pitch` pivot) |
| `leg_femur_tibia_arch.stl` | `8x` | `PETG` / `PLA+` | `0.20 mm`, `4` walls, `40%` infill | High-knee V-arch leg (`+34 mm` femur rise, `-52 mm` tibia drop) |
| `front_claw_vl53_mount.stl` | `2x` *(mirror 1x in slicer)* | `PETG` / `PLA+` | `0.20 mm`, `3` walls, `25%` infill | Front sensor pincer with downward `VL53L0X` pocket & laser window |
| `finray_finger_tpu.stl` | `3x` | **`TPU 95A`** | `0.20 mm`, `3` walls, `15%` infill, slow `35 mm/s` | Compliant Fin-Ray gripper finger with 3 internal flex ribs |

## 2. Regenerating Meshes

```bash
uv run python hardware/cad/generate_stl.py
```

> **Batch 1 Prototype Tip:** Before printing the full 8-leg set, print **`1x leg_coxa_bracket.stl` + `1x leg_femur_tibia_arch.stl` + `1x finray_finger_tpu.stl`** to verify `FDM_CLEARANCE_MM` (`0.20 mm` default in `generate_stl.py`) on your specific 3D printer.
