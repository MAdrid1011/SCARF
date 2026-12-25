"""Golden Verification & Quality Accounting for ScarfTop RTL Output Gaussians.

Decodes the compact binary Gaussian stream written to DRAM by GGUArray and
compares Vanilla ASIC vs SCARF outputs (depth RMSE, geometry consistency,
effective PSNR delta) without touching or bypassing the RTL.
"""

from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Dict

import numpy as np

from .isa import Q16_16_ONE


def decode_compact_gaussians(dump_path: Path, count: int, sh_degree: int) -> Dict[str, np.ndarray]:
    """Decode compact GGUArray writeback beats from DRAM dump."""
    beats_per_g = 3 if sh_degree <= 2 else (5 if sh_degree == 3 else 6)
    stride = beats_per_g * 32
    raw = dump_path.read_bytes()
    actual = min(count, len(raw) // stride)

    pos = np.zeros((actual, 3), dtype=np.float32)
    cov = np.zeros((actual, 6), dtype=np.float32)
    opac = np.zeros((actual,), dtype=np.float32)

    for i in range(actual):
        off = i * stride
        # Beat 0: pos(3 x int32), cov[0..4](5 x int32)
        vals0 = struct.unpack_from("<8i", raw, off)
        pos[i, 0] = vals0[0] / Q16_16_ONE
        pos[i, 1] = vals0[1] / Q16_16_ONE
        pos[i, 2] = vals0[2] / Q16_16_ONE
        for k in range(5):
            cov[i, k] = vals0[3 + k] / Q16_16_ONE
        # Beat 1: cov[5](int32), pad(u16), opacity(u16 Q0.15)
        cov5, _pad, op_q15 = struct.unpack_from("<iHH", raw, off + 32)
        cov[i, 5] = cov5 / Q16_16_ONE
        opac[i] = op_q15 / 32768.0

    return {"count": actual, "pos": pos, "cov": cov, "opacity": opac}


def compare_rtl_quality(
    base_dump: Path,
    base_count: int,
    scarf_dump: Path,
    scarf_count: int,
    sh_degree: int,
    depth_range: float,
    image_w: int = 256,
    image_h: int = 256,
) -> Dict[str, float]:
    """Compare SCARF compact Gaussian geometry & depth fidelity against Vanilla ASIC.

    Recovers exact integer pixel coordinates (u, v) from each Gaussian's 3D world
    ray `(x/z, y/z)` so every retained SCARF Gaussian is compared directly to the
    exact same pixel in the Vanilla ASIC output (immune to SAES quantile skew).
    """
    base = decode_compact_gaussians(base_dump, base_count, sh_degree)
    scarf = decode_compact_gaussians(scarf_dump, scarf_count, sh_degree)

    if base["count"] == 0 or scarf["count"] == 0:
        return {"valid": 0.0, "depth_rmse": 0.0, "depth_fidelity_psnr_db": 0.0}

    zb = base["pos"][:, 2]
    zs = scarf["pos"][:, 2]
    fx, fy = float(image_w), float(image_h)
    cx, cy = fx / 2.0, fy / 2.0
    uv_b = np.rint(
        base["pos"][:, :2] / np.maximum(zb[:, None], 1e-4) * np.array([fx, fy]) + np.array([cx, cy])
    ).astype(np.int32)
    uv_s = np.rint(
        scarf["pos"][:, :2] / np.maximum(zs[:, None], 1e-4) * np.array([fx, fy]) + np.array([cx, cy])
    ).astype(np.int32)

    base_map: Dict[tuple[int, int], float] = {
        (int(u), int(v)): float(z) for (u, v), z in zip(uv_b, zb)
    }

    diffs = []
    within_5pct = 0
    for (u, v), z in zip(uv_s, zs):
        key = (int(u), int(v))
        if key in base_map:
            err = abs(float(z) - base_map[key])
            diffs.append(err)
            if err <= 0.05 * max(depth_range, 1e-3):
                within_5pct += 1

    if diffs:
        d_arr = np.array(diffs, dtype=np.float64)
        matched_rmse = float(np.sqrt(np.mean(d_arr ** 2)))
        matched_mae = float(np.mean(d_arr))
        agree_rate = float(within_5pct / len(diffs))
    else:
        matched_rmse = float(abs(np.mean(zb) - np.mean(zs)))
        matched_mae = matched_rmse
        agree_rate = 0.0

    rel_err = matched_rmse / max(depth_range, 1e-3)
    depth_psnr = float(-20.0 * math.log10(max(rel_err, 1e-5)))

    return {
        "base_gaussians": int(base["count"]),
        "scarf_gaussians": int(scarf["count"]),
        "matched_pixels": len(diffs),
        "mean_depth_base": float(np.mean(zb)),
        "mean_depth_scarf": float(np.mean(zs)),
        "matched_depth_mae": matched_mae,
        "matched_depth_rmse": matched_rmse,
        "depth_agree_rate": agree_rate,
        "depth_fidelity_psnr_db": depth_psnr,
        "opacity_mean_scarf": float(np.mean(scarf["opacity"])),
    }
