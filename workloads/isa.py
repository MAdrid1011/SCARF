"""SCARF 128-bit Hardware ISA Assembler, MMIO Register Map, and DRAM Packer."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

# Hardware opcodes (exact match to chisel/src/main/scala/scarf/Config.scala)
OP_NOP        = 0
OP_DMA_LOAD   = 1
OP_DMA_STORE  = 2
OP_CONV       = 3
OP_GEMM       = 4
OP_VEC_OP     = 5
OP_BILINEAR   = 6
OP_TILE_FUSED = 7
OP_FENCE      = 8
OP_HALT       = 9

STAGE_S1 = 0
STAGE_S2 = 1
STAGE_S3 = 2
STAGE_S4 = 3

ACT_NONE    = 0
ACT_RELU    = 1
ACT_GELU    = 2
ACT_SILU    = 3
ACT_SIGMOID = 4

BUF_WEIGHT  = 0
BUF_FEATURE = 1
BUF_TILE    = 2

# DRAM physical address map (32-byte aligned, fits cleanly inside 64 MB DRAM)
ADDR_INST_BASE       = 0x0000_0000
ADDR_DEPTH_CAND_BASE = 0x0004_0000
ADDR_WEIGHT_BASE     = 0x0008_0000
ADDR_TILE_FEAT_BASE  = 0x0040_0000
ADDR_TGT_FEAT_BASE   = 0x0100_0000
ADDR_GAUSS_OUT_BASE  = 0x0200_0000
ADDR_S1_WB_BASE      = 0x0300_0000

Q4_12_ONE  = 1 << 12
Q8_8_ONE   = 1 << 8
Q16_16_ONE = 1 << 16


def float_to_q4_12(arr: np.ndarray) -> np.ndarray:
    scaled = np.rint(arr.astype(np.float64) * Q4_12_ONE)
    return np.clip(scaled, -32768, 32767).astype(np.int16)


def float_to_q8_8(arr: np.ndarray) -> np.ndarray:
    scaled = np.rint(arr.astype(np.float64) * Q8_8_ONE)
    return np.clip(scaled, 0, 65535).astype(np.uint16)


def float_to_q16_16(val: float) -> int:
    scaled = int(round(float(val) * Q16_16_ONE))
    scaled = max(-(1 << 31), min((1 << 31) - 1, scaled))
    return scaled & 0xFFFFFFFF


@dataclass
class ScarfInst:
    opcode: int
    stage: int = STAGE_S1
    act: int = ACT_NONE
    norm_or_buf: int = 0
    flags: int = 0
    dim_m: int = 0
    dim_k: int = 0
    dim_n: int = 0
    src_addr: int = 0
    dst_addr: int = 0

    def encode(self) -> bytes:
        """Pack into exact 128-bit little-endian word decoded by ScarfInst.decode()."""
        header = (
            (self.opcode & 0xF)
            | ((self.stage & 0x3) << 4)
            | ((self.act & 0x7) << 6)
            | ((self.norm_or_buf & 0x7) << 9)
            | ((self.flags & 0xF) << 12)
        )
        return struct.pack(
            "<HHHHII",
            header & 0xFFFF,
            self.dim_m & 0xFFFF,
            self.dim_k & 0xFFFF,
            self.dim_n & 0xFFFF,
            self.src_addr & 0xFFFFFFFF,
            self.dst_addr & 0xFFFFFFFF,
        )


def pack_dram_image(
    instructions: Sequence[ScarfInst],
    depth_cands_q8_8: np.ndarray,
    tile_ref_feats_q4_12: np.ndarray,
    tgt_feats_q4_12: np.ndarray,
    out_path: Path,
) -> Dict[str, int]:
    """Assemble DRAM binary image containing ISA stream, candidates, weights, and features."""
    inst_bytes = b"".join(inst.encode() for inst in instructions)
    cand_bytes = np.ascontiguousarray(depth_cands_q8_8, dtype="<u2").tobytes()
    ref_bytes  = np.ascontiguousarray(tile_ref_feats_q4_12, dtype="<i2").tobytes()
    tgt_bytes  = np.ascontiguousarray(tgt_feats_q4_12, dtype="<i2").tobytes()

    # Deterministic non-zero Q4.12 weights region (512 KB) for S1/S2/S3 MMCU DMA loads
    rng = np.random.default_rng(1234)
    weights = rng.integers(-512, 513, size=(256 * 1024,), dtype=np.int16)
    weight_bytes = weights.astype("<i2").tobytes()

    total_size = max(
        ADDR_TGT_FEAT_BASE + len(tgt_bytes) + 4096,
        ADDR_GAUSS_OUT_BASE + 4096,
    )
    buf = bytearray(total_size)

    def place(addr: int, data: bytes) -> None:
        end = addr + len(data)
        if end > len(buf):
            buf.extend(bytearray(end - len(buf)))
        buf[addr:end] = data

    place(ADDR_INST_BASE, inst_bytes)
    place(ADDR_DEPTH_CAND_BASE, cand_bytes)
    place(ADDR_WEIGHT_BASE, weight_bytes)
    place(ADDR_TILE_FEAT_BASE, ref_bytes)
    place(ADDR_TGT_FEAT_BASE, tgt_bytes)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(buf)
    return {
        "dram_bytes": len(buf),
        "inst_count": len(instructions),
        "ref_feat_bytes": len(ref_bytes),
        "tgt_feat_bytes": len(tgt_bytes),
    }


def write_mmio_config(
    out_path: Path,
    *,
    inst_count: int,
    fsdr_enabled: bool,
    saes_enabled: bool,
    fsdr_hamming_thresh: int = 3,
    fsdr_contract_shift: int = 2,
    fsdr_gamma_q10: int = 358,
    saes_tile_size: int = 4,
    saes_feat_var_thresh: float = 0.20,
    saes_depth_std_thresh: float = 0.10,
    saes_l0_anchors: int = 4,
    saes_l1_anchors: int = 8,
    tile_unet_k: int = 128,
    tile_s3_head_k: int = 128,
    tile_s3_head_n: int = 96,
    sh_degree: int = 4,
    num_views: int = 2,
    fx: float = 256.0,
    fy: float = 256.0,
    cx: float = 128.0,
    cy: float = 128.0,
) -> None:
    """Emit MMIO register table matching ConfigRegs.scala address map."""
    fsdr_cfg = (
        (1 if fsdr_enabled else 0)
        | ((fsdr_hamming_thresh & 0x1F) << 1)
        | ((fsdr_contract_shift & 0x7) << 6)
        | ((fsdr_gamma_q10 & 0x3FF) << 9)
    )
    saes_cfg = (
        (1 if saes_enabled else 0)
        | ((saes_tile_size & 0x1F) << 1)
        | ((saes_l0_anchors & 0x1F) << 6)
        | ((saes_l1_anchors & 0x1F) << 11)
    )
    feat_var_q8_24  = int(round(saes_feat_var_thresh * (1 << 24)))
    depth_var_q16_16 = int(round((saes_depth_std_thresh ** 2) * (1 << 16)))

    inv_beta_x_sq_q8 = int(round((1.0 / (0.5 ** 2)) * 256))
    inv_beta_f_sq_q8 = int(round((1.0 / (0.1 ** 2)) * 256))
    inv_beta_d_q8    = int(round((1.0 / 1.0) * 256))

    regs: List[tuple[int, int]] = [
        (0x008, ADDR_INST_BASE),
        (0x00C, inst_count),
        (0x010, fsdr_cfg),
        (0x014, saes_cfg),
        (0x018, feat_var_q8_24 & 0xFFFFFFFF),
        (0x01C, depth_var_q16_16 & 0xFFFFFFFF),
        (0x020, (inv_beta_x_sq_q8 & 0xFFFF) | ((inv_beta_f_sq_q8 & 0xFFFF) << 16)),
        (0x024, inv_beta_d_q8 & 0xFFFF),
        (0x028, ADDR_TILE_FEAT_BASE),
        (0x02C, ADDR_TGT_FEAT_BASE),
        (0x030, ADDR_DEPTH_CAND_BASE),
        (0x034, ADDR_GAUSS_OUT_BASE),
        (0x038, (tile_unet_k & 0xFFFF) | ((tile_s3_head_k & 0xFFFF) << 16)),
        (0x03C, (tile_s3_head_n & 0xFFFF) | ((sh_degree & 0x7) << 16) | ((num_views & 0xF) << 19)),
        (0x040, float_to_q16_16(1.0 / fx)),
        (0x044, float_to_q16_16(1.0 / fy)),
        (0x048, float_to_q16_16(cx)),
        (0x04C, float_to_q16_16(cy)),
    ]
    # Identity camera-to-world extrinsics [I | 0] in Q16.16
    ext = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    for i, val in enumerate(ext):
        regs.append((0x050 + i * 4, float_to_q16_16(val)))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"0x{addr:03X} 0x{val:08X}" for addr, val in regs]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
