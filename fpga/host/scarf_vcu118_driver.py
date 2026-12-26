#!/usr/bin/env python3
"""Host-Side PCIe XDMA Driver for the SCARF VCU118 FPGA SoC.

Demonstrates the complete end-to-end host <-> VCU118 dataflow:
  1. Image / Workload Input (Host -> DDR4 via /dev/xdma0_h2c_0):
       - Packs multi-view RGB images, camera intrinsics/extrinsics, model weights,
         and compiled 128-bit SCARF ISA binary into VCU118 DDR4 SDRAM C1.
  2. CSR Control & Launch (Host -> BAR0 via /dev/xdma0_user):
       - Programs ConfigRegs base addresses, FSDR/SAES switches, camera matrices,
         and pulses CTRL.start (0x000 = 0x1).
  3. Interrupt / Completion Wait (MSI-X /dev/xdma0_events_0 or STATUS poll):
       - Reads 64-bit hardware performance counters (cycles, FSDR hits, SAES tiles,
         DRAM beats, GAUSSIANS_EMITTED @ 0x188).
  4. 3D Gaussian Primitive Output (DDR4 -> Host via /dev/xdma0_c2h_0):
       - Reads N_G packed 3D Gaussian records (pos, upper-triangular 3D cov,
         opacity, SH bands 0..2) from DDR4 and exports a standard 3DGS `.ply` file!
"""

from __future__ import annotations

import argparse
import mmap
import os
import struct
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from workloads.isa import Q16_16_ONE  # noqa: E402
from workloads.models import compile_workload  # noqa: E402


# ═════════════════════════════════════════════════════════════════════════════
# VCU118 SoC Physical DDR4 Memory Map (2 GB window into 2.5 GB DDR4 SDRAM C1)
# ═════════════════════════════════════════════════════════════════════════════
DDR4_INST_BASE       = 0x0000_0000  #  16 MB: Compiled 128-bit SCARF ISA binary
DDR4_WEIGHT_BASE     = 0x0100_0000  # 240 MB: Quantized Q4.12 model weights
DDR4_IMG_FEAT_BASE   = 0x1000_0000  # 256 MB: Multi-view input images & S1 features
DDR4_TGT_FEAT_BASE   = 0x1800_0000  # 128 MB: Target-view features (multi-view stereo)
DDR4_DEPTH_CAND_BASE = 0x2000_0000  # 256 MB: Depth candidate planes / cost volume
DDR4_GAUSS_OUT_BASE  = 0x3000_0000  # 256 MB: Output 3D Gaussian primitive stream

# SCARF AXI4-Lite CSR Offsets (matching ConfigRegs.scala, BAR0 offset 0x0000)
REG_CTRL             = 0x000
REG_STATUS           = 0x004
REG_INST_BASE        = 0x008
REG_INST_COUNT       = 0x00C
REG_FSDR_CFG         = 0x010
REG_SAES_CFG         = 0x014
REG_SAES_FEAT_TH     = 0x018
REG_SAES_DEPTH_TH    = 0x01C
REG_TILE_FEAT_BASE   = 0x028
REG_TGT_FEAT_BASE    = 0x02C
REG_DEPTH_CAND_BASE  = 0x030
REG_GAUSS_OUT_BASE   = 0x034
REG_TILE_UNET_K      = 0x038
REG_TILE_S3_CFG      = 0x03C
REG_CAM_INV_FX       = 0x040
REG_CAM_INV_FY       = 0x044
REG_CAM_CX           = 0x048
REG_CAM_CY           = 0x04C
REG_CAM_EXTR_BASE    = 0x050
REG_PERF_CYCLES_LO   = 0x100
REG_PERF_CYCLES_HI   = 0x104
REG_PERF_FSDR_Q      = 0x15C
REG_PERF_FSDR_HITS   = 0x160
REG_PERF_GAUSS_BASE  = 0x184
REG_PERF_GAUSS_EMIT  = 0x188


class ScarfVCU118Device:
    """Thin Python wrapper around Xilinx XDMA Linux character devices."""

    def __init__(self, dev_prefix: str = "/dev/xdma0", csr_bar_size: int = 0x10000):
        self.h2c_path = f"{dev_prefix}_h2c_0"
        self.c2h_path = f"{dev_prefix}_c2h_0"
        self.user_path = f"{dev_prefix}_user"
        self.irq_path = f"{dev_prefix}_events_0"
        self.csr_bar_size = csr_bar_size
        self._fd_user = -1
        self._csr_mm = None

    def open(self) -> None:
        self._fd_user = os.open(self.user_path, os.O_RDWR | os.O_SYNC)
        self._csr_mm = mmap.mmap(
            self._fd_user, self.csr_bar_size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE
        )

    def close(self) -> None:
        if self._csr_mm is not None:
            self._csr_mm.close()
            self._csr_mm = None
        if self._fd_user >= 0:
            os.close(self._fd_user)
            self._fd_user = -1

    def write_reg(self, offset: int, val: int) -> None:
        assert self._csr_mm is not None
        struct.pack_into("<I", self._csr_mm, offset, val & 0xFFFF_FFFF)

    def read_reg(self, offset: int) -> int:
        assert self._csr_mm is not None
        return struct.unpack_from("<I", self._csr_mm, offset)[0]

    def dma_write_ddr4(self, ddr_addr: int, payload: bytes) -> None:
        """DMA transfer Host RAM -> VCU118 DDR4 via PCIe Gen3 x8 H2C channel."""
        with open(self.h2c_path, "wb", buffering=0) as f:
            f.seek(ddr_addr)
            f.write(payload)

    def dma_read_ddr4(self, ddr_addr: int, num_bytes: int) -> bytes:
        """DMA transfer VCU118 DDR4 -> Host RAM via PCIe Gen3 x8 C2H channel."""
        with open(self.c2h_path, "rb", buffering=0) as f:
            f.seek(ddr_addr)
            return f.read(num_bytes)

    def wait_done(self, timeout_s: float = 10.0, use_irq: bool = True) -> None:
        if use_irq and Path(self.irq_path).exists():
            with open(self.irq_path, "rb", buffering=0) as irq_f:
                irq_f.read(4)
            return
        t0 = time.monotonic()
        while (self.read_reg(REG_STATUS) & 0x2) == 0:
            if time.monotonic() - t0 > timeout_s:
                raise TimeoutError("Timed out waiting for SCARF FPGA STATUS.done")
            time.sleep(0.0005)


def decode_gaussian_buffer(raw: bytes, count: int, sh_degree: int) -> Dict[str, np.ndarray]:
    """Decode compact GGUArray 256-bit AXI4 beats into float32 3D Gaussian arrays."""
    beats_per_g = 3 if sh_degree <= 2 else (5 if sh_degree == 3 else 6)
    stride = beats_per_g * 32
    actual = min(count, len(raw) // stride)

    pos = np.zeros((actual, 3), dtype=np.float32)
    cov = np.zeros((actual, 6), dtype=np.float32)
    opac = np.zeros((actual,), dtype=np.float32)
    sh_dc = np.zeros((actual, 3), dtype=np.float32)

    for i in range(actual):
        off = i * stride
        vals0 = struct.unpack_from("<8i", raw, off)
        pos[i] = [vals0[0] / Q16_16_ONE, vals0[1] / Q16_16_ONE, vals0[2] / Q16_16_ONE]
        cov[i, :5] = [vals0[3 + k] / Q16_16_ONE for k in range(5)]
        cov5, _pad, op_q15, dc0, dc1, dc2 = struct.unpack_from("<iHHhhh", raw, off + 32)
        cov[i, 5] = cov5 / Q16_16_ONE
        opac[i] = op_q15 / 32768.0
        sh_dc[i] = [dc0 / 4096.0, dc1 / 4096.0, dc2 / 4096.0]

    return {"pos": pos, "cov": cov, "opacity": opac, "sh_dc": sh_dc}


def export_gaussians_ply(gaussians: Dict[str, np.ndarray], ply_path: Path) -> None:
    """Export decoded 3D Gaussian primitives to standard binary little-endian `.ply`."""
    pos = gaussians["pos"]
    cov = gaussians["cov"]
    opac = gaussians["opacity"]
    sh_dc = gaussians["sh_dc"]
    n = pos.shape[0]
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float cov_00\nproperty float cov_01\nproperty float cov_02\n"
        "property float cov_11\nproperty float cov_12\nproperty float cov_22\n"
        "property float opacity\n"
        "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
        "end_header\n"
    ).encode("ascii")
    body = np.column_stack([pos, cov, opac[:, None], sh_dc]).astype("<f4").tobytes()
    ply_path.parent.mkdir(parents=True, exist_ok=True)
    ply_path.write_bytes(header + body)


def main() -> None:
    ap = argparse.ArgumentParser(description="SCARF VCU118 PCIe XDMA Host Driver")
    ap.add_argument("--model", default="transplat", choices=("transplat", "mvsplat", "depthsplat"))
    ap.add_argument("--dataset", default="re10k", choices=("re10k", "acid", "dtu"))
    ap.add_argument("--dev", default="/dev/xdma0", help="XDMA device prefix")
    ap.add_argument("--out-ply", type=Path, default=Path("scarf_vcu118_out.ply"))
    ap.add_argument("--dry-run", action="store_true", help="Compile workload & verify DDR4 layout without hardware")
    args = ap.parse_args()

    tmp_dir = Path("/tmp/scarf_vcu118_pkg")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    pkg = compile_workload(args.model, args.dataset, tmp_dir, scale_div=1)
    dram_bytes = Path(pkg["dram_bin"]).read_bytes()
    sh_degree = int(pkg["sh_degree"])

    print(
        f"[SCARF-VCU118] Compiled {args.model}/{args.dataset}: "
        f"DDR4 image={len(dram_bytes)/1e6:.2f} MB, insts={pkg['inst_count']}, "
        f"SH degree={sh_degree}, out_base=0x{pkg['gauss_out_base']:08x}"
    )
    if args.dry_run:
        print("[SCARF-VCU118] Dry-run complete (no PCIe hardware accessed).")
        return

    dev = ScarfVCU118Device(args.dev)
    dev.open()
    try:
        # 1. H2C DMA: Upload multi-view images + weights + ISA binary into VCU118 DDR4
        t_h2c = time.monotonic()
        dev.dma_write_ddr4(0x0000_0000, dram_bytes)
        h2c_ms = (time.monotonic() - t_h2c) * 1e3

        # 2. BAR0 CSRs: Program base addresses, FSDR/SAES, camera matrices & launch
        dev.write_reg(REG_INST_BASE, pkg["inst_base"])
        dev.write_reg(REG_INST_COUNT, pkg["inst_count"])
        dev.write_reg(REG_TILE_FEAT_BASE, pkg["tile_feat_base"])
        dev.write_reg(REG_TGT_FEAT_BASE, pkg["tgt_feat_base"])
        dev.write_reg(REG_DEPTH_CAND_BASE, pkg["depth_cand_base"])
        dev.write_reg(REG_GAUSS_OUT_BASE, pkg["gauss_out_base"])
        dev.write_reg(REG_FSDR_CFG, 1 | (3 << 1) | (2 << 6) | (102 << 9))
        dev.write_reg(REG_SAES_CFG, 1 | (4 << 1) | (4 << 6) | (8 << 11))
        dev.write_reg(REG_CTRL, 0x3)  # flush FSDR + startPulse

        # 3. Wait for MSI-X completion interrupt / STATUS.done
        t_exec = time.monotonic()
        dev.wait_done()
        exec_ms = (time.monotonic() - t_exec) * 1e3

        cycles = dev.read_reg(REG_PERF_CYCLES_LO) | (dev.read_reg(REG_PERF_CYCLES_HI) << 32)
        n_gauss = dev.read_reg(REG_PERF_GAUSS_EMIT)
        beats_per_g = 3 if sh_degree <= 2 else (5 if sh_degree == 3 else 6)
        out_bytes = n_gauss * beats_per_g * 32

        # 4. C2H DMA: Read back emitted 3D Gaussian primitives & export .ply
        t_c2h = time.monotonic()
        raw_g = dev.dma_read_ddr4(pkg["gauss_out_base"], out_bytes)
        c2h_ms = (time.monotonic() - t_c2h) * 1e3

        gauss = decode_gaussian_buffer(raw_g, n_gauss, sh_degree)
        export_gaussians_ply(gauss, args.out_ply)
        print(
            f"[SCARF-VCU118] Done! H2C={h2c_ms:.2f}ms | FPGA={exec_ms:.2f}ms "
            f"({cycles:,} cyc) | C2H={c2h_ms:.2f}ms | Emitted={n_gauss:,} Gaussians -> {args.out_ply}"
        )
    finally:
        dev.close()


if __name__ == "__main__":
    main()
