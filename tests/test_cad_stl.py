"""Verification tests for Phase 2 parametric binary STL meshes (watertightness & scale)."""

import importlib.util
import struct
from pathlib import Path

import numpy as np
import pytest

CAD_SCRIPT = Path(__file__).resolve().parents[1] / "hardware" / "cad" / "generate_stl.py"


def _load_cad_module():
    spec = importlib.util.spec_from_file_location("generate_stl", CAD_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _read_binary_stl(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    assert len(raw) >= 84
    (n_tris,) = struct.unpack("<I", raw[80:84])
    assert len(raw) == 84 + 50 * n_tris
    tris = np.empty((n_tris, 3, 3), dtype=np.float64)
    offset = 84
    for i in range(n_tris):
        vals = struct.unpack("<12fH", raw[offset : offset + 50])
        tris[i, 0] = vals[3:6]
        tris[i, 1] = vals[6:9]
        tris[i, 2] = vals[9:12]
        offset += 50
    return tris


def _signed_volume_mm3(tris: np.ndarray) -> float:
    v0, v1, v2 = tris[:, 0], tris[:, 1], tris[:, 2]
    return float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)


def _assert_watertight_manifold(tris: np.ndarray) -> None:
    edge_counts: dict[tuple[tuple[int, ...], tuple[int, ...]], int] = {}
    for tri in tris:
        pts = [tuple(np.round(p * 1000.0).astype(int).tolist()) for p in tri]
        for k in range(3):
            e = (pts[k], pts[(k + 1) % 3])
            edge_counts[e] = edge_counts.get(e, 0) + 1
    for (u, v), cnt in edge_counts.items():
        assert cnt == 1, f"Duplicate half-edge {u}->{v}"
        assert edge_counts.get((v, u), 0) == 1, f"Unpaired boundary edge {u}->{v}"


def test_parametric_stls_are_watertight_and_match_dimensions(tmp_path: Path) -> None:
    """Verify all 5 generated STL meshes are watertight, positive-volume, and 1:1 mm scale."""
    mod = _load_cad_module()
    saved = mod.generate_all_stls(out_dir=tmp_path)
    assert set(saved.keys()) == {
        "torso_chassis",
        "leg_coxa_bracket",
        "leg_femur_tibia_arch",
        "front_claw_vl53_mount",
        "finray_finger_tpu",
    }

    for name, stl_path in saved.items():
        tris = _read_binary_stl(stl_path)
        assert tris.shape[0] > 20
        assert np.all(np.isfinite(tris))
        vol = _signed_volume_mm3(tris)
        assert vol > 100.0, f"{name} has non-positive volume: {vol}"
        _assert_watertight_manifold(tris)

    torso_tris = _read_binary_stl(saved["torso_chassis"]).reshape(-1, 3)
    span = torso_tris.max(axis=0) - torso_tris.min(axis=0)
    assert pytest.approx(span[0], abs=0.1) == 180.0
    assert pytest.approx(span[1], abs=0.1) == 66.0
    assert pytest.approx(span[2], abs=0.1) == 14.0
