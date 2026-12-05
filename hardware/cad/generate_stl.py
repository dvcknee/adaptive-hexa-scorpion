"""Parametric 1:1 millimeter binary STL generator for Phase 2 3D-printed parts."""

import struct
from collections.abc import Callable
from pathlib import Path

import numpy as np

DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "stl"
FDM_CLEARANCE_MM = 0.20


def _grid_to_triangles(
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    solid: np.ndarray,
    warp: Callable[[np.ndarray], np.ndarray] | None = None,
) -> np.ndarray:
    """Convert a 3D nonuniform rectilinear boolean solid[nx, ny, nz] to watertight triangles."""
    nx, ny, nz = solid.shape
    quads: list[tuple[tuple[float, float, float], ...]] = []

    def is_filled(ix: int, iy: int, iz: int) -> bool:
        if ix < 0 or ix >= nx or iy < 0 or iy >= ny or iz < 0 or iz >= nz:
            return False
        return bool(solid[ix, iy, iz])

    for ix in range(nx):
        x0, x1 = float(xs[ix]), float(xs[ix + 1])
        for iy in range(ny):
            y0, y1 = float(ys[iy]), float(ys[iy + 1])
            for iz in range(nz):
                if not solid[ix, iy, iz]:
                    continue
                z0, z1 = float(zs[iz]), float(zs[iz + 1])
                # -Z face
                if not is_filled(ix, iy, iz - 1):
                    quads.append(((x0, y0, z0), (x0, y1, z0), (x1, y1, z0), (x1, y0, z0)))
                # +Z face
                if not is_filled(ix, iy, iz + 1):
                    quads.append(((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)))
                # -Y face
                if not is_filled(ix, iy - 1, iz):
                    quads.append(((x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)))
                # +Y face
                if not is_filled(ix, iy + 1, iz):
                    quads.append(((x1, y1, z0), (x0, y1, z0), (x0, y1, z1), (x1, y1, z1)))
                # -X face
                if not is_filled(ix - 1, iy, iz):
                    quads.append(((x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1)))
                # +X face
                if not is_filled(ix + 1, iy, iz):
                    quads.append(((x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)))

    tris = np.empty((len(quads) * 2, 3, 3), dtype=np.float64)
    for idx, (p0, p1, p2, p3) in enumerate(quads):
        tris[2 * idx] = (p0, p1, p2)
        tris[2 * idx + 1] = (p0, p2, p3)

    if warp is not None:
        flat = tris.reshape(-1, 3)
        tris = warp(flat).reshape(-1, 3, 3)
    return tris


def write_binary_stl(path: Path, triangles: np.ndarray, header_text: str) -> Path:
    """Write an (N, 3, 3) float64 triangle array to a standard binary STL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    header = header_text.encode("ascii", errors="ignore")[:80].ljust(80, b"\x00")
    n_tris = int(triangles.shape[0])

    v0 = triangles[:, 0, :]
    v1 = triangles[:, 1, :]
    v2 = triangles[:, 2, :]
    normals = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, np.maximum(norms, 1e-12))

    with path.open("wb") as f:
        f.write(header)
        f.write(struct.pack("<I", n_tris))
        for i in range(n_tris):
            f.write(
                struct.pack(
                    "<12fH",
                    float(normals[i, 0]),
                    float(normals[i, 1]),
                    float(normals[i, 2]),
                    float(v0[i, 0]),
                    float(v0[i, 1]),
                    float(v0[i, 2]),
                    float(v1[i, 0]),
                    float(v1[i, 1]),
                    float(v1[i, 2]),
                    float(v2[i, 0]),
                    float(v2[i, 1]),
                    float(v2[i, 2]),
                    0,
                )
            )
    return path


def build_torso_chassis() -> np.ndarray:
    """180 x 66 x 14 mm chassis deck with 44 mm X-spaced leg bays & M3 electronics holes."""
    c = FDM_CLEARANCE_MM
    m3 = 1.6 + c * 0.5  # half-width of 3.2 mm M3 clearance slot/hole
    leg_xs = [-74.0, -30.0, 14.0, 58.0]  # 44 mm spacing matching scorpion.xml
    pca_xs = [-45.0, 15.0]
    pca_ys = [-18.0, 18.0]

    xs_set = {-90.0, -82.0, 82.0, 90.0}
    for lx in leg_xs:
        xs_set.update([lx - 10.5 - c, lx + 10.5 + c])
    for px in pca_xs:
        xs_set.update([px - m3, px + m3])

    ys_set = {-33.0, -29.0, -21.0, 21.0, 29.0, 33.0, -m3, m3}
    for py in pca_ys:
        ys_set.update([py - m3, py + m3])

    xs = np.array(sorted(xs_set), dtype=np.float64)
    ys = np.array(sorted(ys_set), dtype=np.float64)
    zs = np.array([0.0, 4.0, 14.0], dtype=np.float64)
    xc = 0.5 * (xs[:-1] + xs[1:])
    yc = 0.5 * (ys[:-1] + ys[1:])

    solid = np.zeros((len(xc), len(yc), 2), dtype=bool)
    # Layer 0 (0..4 mm): full 180x66 deck minus 8 servo pockets & M3 board standoffs
    solid[:, :, 0] = True
    for lx in leg_xs:
        in_x = np.abs(xc - lx) < (10.5 + c)
        in_y_l = yc > 21.0
        in_y_r = yc < -21.0
        solid[np.ix_(in_x, in_y_l | in_y_r, [0])] = False

    for px in pca_xs:
        for py in pca_ys:
            hx = np.abs(xc - px) < m3
            hy = np.abs(yc - py) < m3
            solid[np.ix_(hx, hy, [0])] = False

    # Rear tail base M3 mount hole
    solid[np.ix_(xc < -82.0, np.abs(yc) < m3, [0])] = False

    # Layer 1 (4..14 mm): longitudinal spine stiffeners along y in [-21..-17] and [17..21]
    spine_y = (np.abs(yc) > 18.0) & (np.abs(yc) <= 21.0)
    spine_x = (xc >= -82.0) & (xc <= 82.0)
    solid[np.ix_(spine_x, spine_y, [1])] = True
    return _grid_to_triangles(xs, ys, zs, solid)


def build_leg_coxa_bracket() -> np.ndarray:
    """20 mm offset U-bracket linking hip_yaw output horn to femur_pitch servo."""
    m3 = 1.7
    xs = np.array([0.0, 4.0, 16.0, 20.0, 24.0], dtype=np.float64)
    ys = np.array([-14.0, -10.0, -m3, m3, 10.0, 14.0], dtype=np.float64)
    zs = np.array([-13.0, -9.0, -m3, m3, 9.0, 13.0], dtype=np.float64)
    xc = 0.5 * (xs[:-1] + xs[1:])
    yc = 0.5 * (ys[:-1] + ys[1:])
    zc = 0.5 * (zs[:-1] + zs[1:])

    solid = np.zeros((len(xc), len(yc), len(zc)), dtype=bool)
    # Proximal horn flange at x in [0..4]
    solid[xc < 4.0, :, :] = True
    # Top & bottom U-arms extending 20 mm to femur pivot (z in [-13..-9] and [9..13])
    arm_z = np.abs(zc) > 9.0
    solid[np.ix_(xc >= 4.0, np.ones(len(yc), dtype=bool), arm_z)] = True
    # M3 pivot holes on proximal flange (z & y center) and distal U-arms (x in [16..20])
    solid[np.ix_(xc < 4.0, np.abs(yc) < m3, np.abs(zc) < m3)] = False
    solid[np.ix_((xc > 16.0) & (xc < 20.0), np.abs(yc) < m3, arm_z)] = False
    return _grid_to_triangles(xs, ys, zs, solid)


def build_leg_femur_tibia_arch() -> np.ndarray:
    """V-arch scorpion leg (47 mm femur rise + 58 mm tibia drop, total 105 mm reach)."""
    m3 = 1.7
    xs = np.linspace(0.0, 92.0, 19)
    ys = np.array([-6.0, -m3, m3, 6.0], dtype=np.float64)
    zs = np.array([0.0, 7.0], dtype=np.float64)
    xc = 0.5 * (xs[:-1] + xs[1:])
    yc = 0.5 * (ys[:-1] + ys[1:])

    solid = np.ones((len(xc), len(yc), 1), dtype=bool)
    # Proximal M3 servo horn hole at x in [5..10]
    solid[np.ix_((xc > 4.0) & (xc < 11.0), np.abs(yc) < m3, [0])] = False

    def arch_warp(pts: np.ndarray) -> np.ndarray:
        out = pts.copy()
        x = pts[:, 0]
        # High-knee V-arch: rises +34 mm up to x=42 mm (femur), then drops -52 mm to x=92 mm (tibia)
        knee_x = 42.0
        rise = np.where(
            x <= knee_x,
            34.0 * (x / knee_x),
            34.0 - 52.0 * ((x - knee_x) / (92.0 - knee_x)),
        )
        # Taper Y width slightly toward foot tip for 15 mm TPU boot fit
        taper = 1.0 - 0.35 * (x / 92.0)
        out[:, 1] = pts[:, 1] * taper
        out[:, 2] = pts[:, 2] + rise
        return out

    return _grid_to_triangles(xs, ys, zs, solid, warp=arch_warp)


def build_front_claw_vl53_mount() -> np.ndarray:
    """Front sensor pincer arm with downward VL53L0X optical window & M2.5 mounts."""
    xs = np.array([0.0, 4.0, 68.0, 73.0, 81.0, 86.0, 92.0], dtype=np.float64)
    ys = np.array([-9.0, -5.5, -1.4, 1.4, 5.5, 9.0], dtype=np.float64)
    zs = np.array([0.0, 3.5, 8.0], dtype=np.float64)
    xc = 0.5 * (xs[:-1] + xs[1:])
    yc = 0.5 * (ys[:-1] + ys[1:])

    solid = np.ones((len(xc), len(yc), 2), dtype=bool)
    # Pocket under distal tip (z in [0..3.5], x in [68..86]) for VL53L0X PCB + optical window
    in_pcb_x = (xc > 68.0) & (xc < 86.0)
    in_pcb_y = np.abs(yc) < 5.5
    solid[np.ix_(in_pcb_x, in_pcb_y, [0])] = False
    # Optical laser window through top wall at x in [73..81]
    in_win_x = (xc > 73.0) & (xc < 81.0)
    solid[np.ix_(in_win_x, np.abs(yc) < 5.5, [1])] = False
    # Proximal M3 chassis mount hole at x in [0..4]
    solid[np.ix_(xc < 4.0, np.abs(yc) < 1.4, [0, 1])] = False

    def claw_warp(pts: np.ndarray) -> np.ndarray:
        out = pts.copy()
        x = pts[:, 0]
        # Sweep outward +36 mm then curve inward slightly like scorpion.xml pincer
        sweep = np.where(x <= 48.0, 36.0 * (x / 48.0), 36.0 - 8.0 * ((x - 48.0) / 44.0))
        out[:, 1] = pts[:, 1] + sweep
        return out

    return _grid_to_triangles(xs, ys, zs, solid, warp=claw_warp)


def build_finray_finger_tpu() -> np.ndarray:
    """38 mm compliant Fin-Ray finger with 3 internal cross-ribs for TPU 95A printing."""
    xs = np.array([0.0, 2.2, 11.8, 14.0], dtype=np.float64)
    ys = np.array([0.0, 9.0], dtype=np.float64)
    zs = np.array([0.0, 3.0, 10.0, 12.0, 19.0, 21.0, 28.0, 30.0, 38.0], dtype=np.float64)
    xc = 0.5 * (xs[:-1] + xs[1:])
    zc = 0.5 * (zs[:-1] + zs[1:])

    solid = np.ones((len(xc), 1, len(zc)), dtype=bool)
    # Hollow triangular Fin-Ray windows between cross-ribs (x in [2.2..11.8])
    mid_x = (xc > 2.2) & (xc < 11.8)
    win_z = ((zc > 3.0) & (zc < 10.0)) | ((zc > 12.0) & (zc < 19.0)) | ((zc > 21.0) & (zc < 28.0))
    solid[np.ix_(mid_x, [0], win_z)] = False

    def finray_taper(pts: np.ndarray) -> np.ndarray:
        out = pts.copy()
        z = pts[:, 2]
        # Taper X from 14 mm at base (z=0) to 3.5 mm at tip (z=38)
        scale = 1.0 - 0.75 * (z / 38.0)
        out[:, 0] = 7.0 + (pts[:, 0] - 7.0) * scale
        return out

    return _grid_to_triangles(xs, ys, zs, solid, warp=finray_taper)


def generate_all_stls(out_dir: Path = DEFAULT_OUT_DIR) -> dict[str, Path]:
    """Generate all 5 printable Phase 2 STL meshes and return {part_name: path}."""
    parts = {
        "torso_chassis": (build_torso_chassis(), "Scorpion Phase2 Torso Chassis (mm)"),
        "leg_coxa_bracket": (build_leg_coxa_bracket(), "Scorpion Phase2 Leg Coxa Bracket (mm)"),
        "leg_femur_tibia_arch": (build_leg_femur_tibia_arch(), "Scorpion Phase2 Leg V-Arch (mm)"),
        "front_claw_vl53_mount": (build_front_claw_vl53_mount(), "Scorpion Phase2 VL53L0X Claw (mm)"),
        "finray_finger_tpu": (build_finray_finger_tpu(), "Scorpion Phase2 FinRay TPU Finger (mm)"),
    }
    saved: dict[str, Path] = {}
    for name, (tris, hdr) in parts.items():
        path = write_binary_stl(out_dir / f"{name}.stl", tris, hdr)
        saved[name] = path
    return saved


def main() -> None:
    saved = generate_all_stls()
    for p in saved.values():
        n_tris = (p.stat().st_size - 84) // 50
        print(f"Generated {p.name:28s} | {n_tris:4d} tris | {p.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
