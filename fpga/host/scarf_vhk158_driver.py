#!/usr/bin/env python3
"""On-Board ARM Cortex-A72 Linux Driver & Network Server for SCARF VHK158 SoC.

Runs directly on VHK158's embedded dual-core ARM Cortex-A72 Linux (booted from
the Versal SD slot) and exposes both a CLI runner and a lightweight HTTP API so
a MacBook host can send 2 multi-view images (MVSplat/TranSplat/DepthSplat) over
Ethernet and receive a standard 3DGS `.ply` ready for AGX Orin `gsplat` rendering!

VHK158 Physical Address Map (matching fpga/build_vhk158_soc.tcl):
  - SCARF AXI4-Lite CSRs : 0xA400_0000 (64 KB via CIPS M_AXI_FPD)
  - SCARF Dedicated HBM2e: 0x40_0000_0000 .. 0x40_7FFF_FFFF (2 GB HBM2e window)
    (SCARF's 32-bit M_AXI offsets 0x0000_0000..0x7FFF_FFFF map 1:1 into HBM2e,
     completely isolated from ARM Linux DDR4 DIMM0 RAM!)
"""

from __future__ import annotations

import argparse
import json
import mmap
import os
import struct
import sys
import tempfile
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Dict, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from workloads.isa import Q16_16_ONE
    from workloads.models import compile_workload
except ImportError:
    Q16_16_ONE = 65536.0
    compile_workload = None  # Allows standalone running on VHK158 with precompiled .bin


# ═════════════════════════════════════════════════════════════════════════════
# VHK158 Physical Address Map
# ═════════════════════════════════════════════════════════════════════════════
VHK158_CSR_PHYS_BASE = 0xA400_0000
VHK158_CSR_SIZE      = 0x0001_0000  # 64 KB
VHK158_MEM_PHYS_BASE = 0x08_0000_0000  # Default: 2 GB DDR4 High Window (HBM2e: 0x40_0000_0000)
VHK158_HBM_PHYS_BASE = VHK158_MEM_PHYS_BASE
VHK158_HBM_SIZE      = 0x8000_0000  # 2 GB SCARF memory window

# SCARF AXI4-Lite CSR Offsets (matching ConfigRegs.scala)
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


class ScarfVHK158Device:
    """Direct `/dev/mem` driver for SCARF CSRs + HBM2e on VHK158 ARM A72."""

    def __init__(
        self,
        csr_base: int = VHK158_CSR_PHYS_BASE,
        hbm_base: int = VHK158_HBM_PHYS_BASE,
        core_mhz: float = 100.0,
    ):
        self.csr_base = csr_base
        self.hbm_base = hbm_base
        self.core_mhz = core_mhz
        self._fd = -1
        self._csr_mm: Optional[mmap.mmap] = None

    def open(self) -> None:
        self._fd = os.open("/dev/mem", os.O_RDWR | os.O_SYNC)
        self._csr_mm = mmap.mmap(
            self._fd,
            VHK158_CSR_SIZE,
            mmap.MAP_SHARED,
            mmap.PROT_READ | mmap.PROT_WRITE,
            offset=self.csr_base,
        )

    def close(self) -> None:
        if self._csr_mm is not None:
            self._csr_mm.close()
            self._csr_mm = None
        if self._fd >= 0:
            os.close(self._fd)
            self._fd = -1

    def write_reg(self, offset: int, val: int) -> None:
        assert self._csr_mm is not None
        struct.pack_into("<I", self._csr_mm, offset, val & 0xFFFF_FFFF)

    def read_reg(self, offset: int) -> int:
        assert self._csr_mm is not None
        return struct.unpack_from("<I", self._csr_mm, offset)[0]

    def write_hbm(self, offset: int, data: bytes) -> None:
        """Write payload into VHK158 HBM2e at (hbm_base + offset), page-aligned."""
        page = os.sysconf("SC_PAGE_SIZE")
        aligned_off = (offset // page) * page
        delta = offset - aligned_off
        map_len = ((delta + len(data) + page - 1) // page) * page
        mm = mmap.mmap(
            self._fd,
            map_len,
            mmap.MAP_SHARED,
            mmap.PROT_READ | mmap.PROT_WRITE,
            offset=self.hbm_base + aligned_off,
        )
        try:
            mm[delta : delta + len(data)] = data
        finally:
            mm.close()

    def read_hbm(self, offset: int, num_bytes: int) -> bytes:
        """Read payload from VHK158 HBM2e at (hbm_base + offset), page-aligned."""
        page = os.sysconf("SC_PAGE_SIZE")
        aligned_off = (offset // page) * page
        delta = offset - aligned_off
        map_len = ((delta + num_bytes + page - 1) // page) * page
        mm = mmap.mmap(
            self._fd,
            map_len,
            mmap.MAP_SHARED,
            mmap.PROT_READ,
            offset=self.hbm_base + aligned_off,
        )
        try:
            return bytes(mm[delta : delta + num_bytes])
        finally:
            mm.close()

    def wait_done(self, timeout_s: float = 15.0) -> None:
        t0 = time.monotonic()
        while (self.read_reg(REG_STATUS) & 0x2) == 0:
            if time.monotonic() - t0 > timeout_s:
                st = self.read_reg(REG_STATUS)
                raise TimeoutError(f"SCARF VHK158 STATUS.done timeout (STATUS=0x{st:08x})")
            time.sleep(0.0002)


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


def cov6_to_scale_quat(cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert symmetric 3x3 upper-tri covariance [N,6] to gsplat (log_scale [N,3], quat_wxyz [N,4])."""
    n = cov.shape[0]
    mats = np.zeros((n, 3, 3), dtype=np.float64)
    mats[:, 0, 0] = cov[:, 0]
    mats[:, 0, 1] = mats[:, 1, 0] = cov[:, 1]
    mats[:, 0, 2] = mats[:, 2, 0] = cov[:, 2]
    mats[:, 1, 1] = cov[:, 3]
    mats[:, 1, 2] = mats[:, 2, 1] = cov[:, 4]
    mats[:, 2, 2] = cov[:, 5]

    eigvals, eigvecs = np.linalg.eigh(mats)
    # Enforce right-handed rotation matrices (det = +1)
    dets = np.linalg.det(eigvecs)
    eigvecs[dets < 0, :, 0] *= -1.0

    scales = np.sqrt(np.clip(eigvals, 1e-10, None))
    log_scales = np.log(scales).astype(np.float32)

    # Convert 3x3 rotation matrices to unit quaternions (w, x, y, z)
    quats = np.zeros((n, 4), dtype=np.float32)
    for i in range(n):
        R = eigvecs[i]
        tr = R[0, 0] + R[1, 1] + R[2, 2]
        if tr > 0.0:
            s = np.sqrt(tr + 1.0) * 2.0
            w = 0.25 * s
            x = (R[2, 1] - R[1, 2]) / s
            y = (R[0, 2] - R[2, 0]) / s
            z = (R[1, 0] - R[0, 1]) / s
        elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
            s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
            w = (R[2, 1] - R[1, 2]) / s
            x = 0.25 * s
            y = (R[0, 1] + R[1, 0]) / s
            z = (R[0, 2] + R[2, 0]) / s
        elif R[1, 1] > R[2, 2]:
            s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
            w = (R[0, 2] - R[2, 0]) / s
            x = (R[0, 1] + R[1, 0]) / s
            y = 0.25 * s
            z = (R[1, 2] + R[2, 1]) / s
        else:
            s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
            w = (R[1, 0] - R[0, 1]) / s
            x = (R[0, 2] + R[2, 0]) / s
            y = (R[1, 2] + R[2, 1]) / s
            z = 0.25 * s
        q = np.array([w, x, y, z], dtype=np.float64)
        q /= max(np.linalg.norm(q), 1e-12)
        quats[i] = q.astype(np.float32)

    return log_scales, quats


def export_gsplat_ply_bytes(gaussians: Dict[str, np.ndarray]) -> bytes:
    """Export standard 3DGS / gsplat / SuperSplat compatible binary `.ply` bytes."""
    pos = gaussians["pos"]
    sh_dc = gaussians["sh_dc"]
    opac = np.clip(gaussians["opacity"], 1e-5, 1.0 - 1e-5)
    logit_opac = np.log(opac / (1.0 - opac)).astype(np.float32)
    log_scales, quats = cov6_to_scale_quat(gaussians["cov"])
    n = pos.shape[0]
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
        "property float opacity\n"
        "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
        "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
        "end_header\n"
    ).encode("ascii")
    body = np.column_stack([pos, sh_dc, logit_opac[:, None], log_scales, quats]).astype("<f4").tobytes()
    return header + body


def run_package(dev: ScarfVHK158Device, dram_bytes: bytes, meta: Dict) -> tuple[bytes, Dict]:
    """Load DRAM package to HBM2e, trigger SCARF, collect perf counters & gsplat `.ply`."""
    t_load0 = time.monotonic()
    dev.write_hbm(0x0000_0000, dram_bytes)
    load_ms = (time.monotonic() - t_load0) * 1e3

    dev.write_reg(REG_INST_BASE, int(meta["inst_base"]))
    dev.write_reg(REG_INST_COUNT, int(meta["inst_count"]))
    dev.write_reg(REG_TILE_FEAT_BASE, int(meta["tile_feat_base"]))
    dev.write_reg(REG_TGT_FEAT_BASE, int(meta["tgt_feat_base"]))
    dev.write_reg(REG_DEPTH_CAND_BASE, int(meta["depth_cand_base"]))
    dev.write_reg(REG_GAUSS_OUT_BASE, int(meta["gauss_out_base"]))
    dev.write_reg(REG_FSDR_CFG, 0x1)
    dev.write_reg(REG_SAES_CFG, 0x1)
    dev.write_reg(REG_CTRL, 0x1)  # Start!

    t_exec0 = time.monotonic()
    dev.wait_done()
    wall_ms = (time.monotonic() - t_exec0) * 1e3

    cyc_lo = dev.read_reg(REG_PERF_CYCLES_LO)
    cyc_hi = dev.read_reg(REG_PERF_CYCLES_HI)
    cycles = (cyc_hi << 32) | cyc_lo
    n_gauss = dev.read_reg(REG_PERF_GAUSS_EMIT)
    fsdr_q = dev.read_reg(REG_PERF_FSDR_Q)
    fsdr_h = dev.read_reg(REG_PERF_FSDR_HITS)

    sh_degree = int(meta.get("sh_degree", 2))
    beats_per_g = 3 if sh_degree <= 2 else (5 if sh_degree == 3 else 6)
    out_bytes = max(n_gauss, 1) * beats_per_g * 32

    t_read0 = time.monotonic()
    raw_out = dev.read_hbm(int(meta["gauss_out_base"]), out_bytes)
    read_ms = (time.monotonic() - t_read0) * 1e3

    gaussians = decode_gaussian_buffer(raw_out, n_gauss, sh_degree)
    ply_bytes = export_gsplat_ply_bytes(gaussians)
    hw_ms = cycles / (dev.core_mhz * 1e3)
    stats = {
        "cycles": cycles,
        "core_mhz": dev.core_mhz,
        "hw_latency_ms": round(hw_ms, 3),
        "wall_latency_ms": round(wall_ms, 3),
        "hbm_load_ms": round(load_ms, 3),
        "hbm_read_ms": round(read_ms, 3),
        "gaussians_emitted": n_gauss,
        "fsdr_queries": fsdr_q,
        "fsdr_hits": fsdr_h,
        "ply_bytes": len(ply_bytes),
    }
    return ply_bytes, stats


def serve_http(dev: ScarfVHK158Device, host: str, port: int) -> None:
    """HTTP server: POST /infer (JSON meta header + raw dram_bin body) -> 3DGS .ply."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/health":
                status = dev.read_reg(REG_STATUS)
                body = json.dumps({"ok": True, "status": f"0x{status:08x}", "core_mhz": dev.core_mhz}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_error(404)

        def do_POST(self):
            if self.path != "/infer":
                self.send_error(404)
                return
            length = int(self.headers.get("Content-Length", "0"))
            meta = json.loads(self.headers.get("X-SCARF-Meta", "{}"))
            payload = self.rfile.read(length)
            ply_bytes, stats = run_package(dev, payload, meta)
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("X-SCARF-Stats", json.dumps(stats))
            self.send_header("Content-Length", str(len(ply_bytes)))
            self.end_headers()
            self.wfile.write(ply_bytes)

    srv = HTTPServer((host, port), Handler)
    print(f"[SCARF-VHK158] Listening on http://{host}:{port} (/health, POST /infer)")
    srv.serve_forever()


def main() -> None:
    ap = argparse.ArgumentParser(description="SCARF VHK158 ARM A72 HBM2e Driver & Server")
    ap.add_argument("--model", default="mvsplat", choices=("transplat", "mvsplat", "depthsplat"))
    ap.add_argument("--dataset", default="re10k", choices=("re10k", "acid", "dtu"))
    ap.add_argument("--core-mhz", type=float, default=100.0)
    ap.add_argument("--mem-base", type=lambda s: int(s, 0), default=VHK158_MEM_PHYS_BASE,
                    help="Physical SCARF 2 GB window base (default: 0x0800000000 DDR4 High; HBM2e: 0x4000000000)")
    ap.add_argument("--out-ply", type=Path, default=Path("scarf_vhk158_gsplat.ply"))
    ap.add_argument("--serve", action="store_true", help="Run HTTP inference server on VHK158")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--pkg-bin", type=Path, help="Pre-compiled DRAM binary (optional)")
    ap.add_argument("--pkg-meta", type=Path, help="Pre-compiled JSON metadata (optional)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.serve:
        dev = ScarfVHK158Device(hbm_base=args.mem_base, core_mhz=args.core_mhz)
        dev.open()
        try:
            serve_http(dev, args.host, args.port)
        finally:
            dev.close()
        return

    if args.pkg_bin and args.pkg_meta:
        dram_bytes = args.pkg_bin.read_bytes()
        meta = json.loads(args.pkg_meta.read_text())
    else:
        assert compile_workload is not None, "workloads package not found; pass --pkg-bin and --pkg-meta"
        with tempfile.TemporaryDirectory(prefix="scarf_vhk158_") as td:
            meta = compile_workload(args.model, args.dataset, Path(td), scale_div=1)
            dram_bytes = Path(meta["dram_bin"]).read_bytes()

    print(
        f"[SCARF-VHK158] Package ready: {len(dram_bytes)/1e6:.2f} MB, "
        f"insts={meta['inst_count']}, out_base=0x{int(meta['gauss_out_base']):08x}"
    )
    if args.dry_run:
        return

    dev = ScarfVHK158Device(hbm_base=args.mem_base, core_mhz=args.core_mhz)
    dev.open()
    try:
        ply_bytes, stats = run_package(dev, dram_bytes, meta)
        args.out_ply.parent.mkdir(parents=True, exist_ok=True)
        args.out_ply.write_bytes(ply_bytes)
        print(f"[SCARF-VHK158] Done: {json.dumps(stats, indent=2)}")
        print(f"[SCARF-VHK158] Saved gsplat-ready PLY -> {args.out_ply}")
    finally:
        dev.close()


if __name__ == "__main__":
    main()
