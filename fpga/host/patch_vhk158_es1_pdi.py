#!/usr/bin/env python3
"""Patch Vivado Production VHK158 PDI/BOOT.BIN IDCODE for ES1 silicon boards.

Vivado 2025.2 generates Versal XCVH1582 images targeting production silicon
IDCODE (`0x14d28093`). Early-access EK-VHK158 ES1 boards report PMC TAP
IDCODE `0x04d28093`. This utility patches the Image Header Table (IHT)
IDCODE fields (recomputing each 32-bit inverted IHT checksum) and the CDO
`MASK_POLL` IDCODE words so the PDI boots cleanly on ES1 silicon.

Usage:
  python3 fpga/host/patch_vhk158_es1_pdi.py BOOT.BIN BOOT_ES1.BIN
"""

from __future__ import annotations

import argparse
import struct
from pathlib import Path

PROD_IDCODE = 0x14D28093
ES1_IDCODE = 0x04D28093
IHT_VERSION = 0x01020000
IHT_SIZE_WORDS = 32  # 128 bytes; checksum is word 31


def patch_es1_idcode(data: bytearray, src_id: int = PROD_IDCODE, dst_id: int = ES1_IDCODE) -> tuple[int, int]:
    """Patch all IHT headers (with recomputed checksum) and CDO IDCODE words."""
    src_bytes = struct.pack("<I", src_id)
    dst_bytes = struct.pack("<I", dst_id)

    iht_patched = 0
    cdo_patched = 0

    pos = 0
    while True:
        idx = data.find(src_bytes, pos)
        if idx == -1:
            break
        # Check whether `idx` is field 12 (offset +48 bytes) of a 128-byte Versal IHT
        iht_start = idx - 48
        if iht_start >= 0 and iht_start + 128 <= len(data):
            ver = struct.unpack_from("<I", data, iht_start)[0]
            if ver == IHT_VERSION:
                struct.pack_into("<I", data, idx, dst_id)
                words = struct.unpack_from("<31I", data, iht_start)
                checksum = (~(sum(words) & 0xFFFF_FFFF)) & 0xFFFF_FFFF
                struct.pack_into("<I", data, iht_start + 124, checksum)
                iht_patched += 1
                pos = idx + 4
                continue

        # Otherwise treat as CDO MASK_POLL expected IDCODE word
        data[idx : idx + 4] = dst_bytes
        cdo_patched += 1
        pos = idx + 4

    return iht_patched, cdo_patched


def main() -> None:
    ap = argparse.ArgumentParser(description="Patch VHK158 PDI/BOOT.BIN IDCODE from Production to ES1")
    ap.add_argument("input_bin", type=Path, help="Input Vivado BOOT.BIN or .pdi")
    ap.add_argument("output_bin", type=Path, help="Output ES1-patched BOOT.BIN or .pdi")
    args = ap.parse_args()

    buf = bytearray(args.input_bin.read_bytes())
    n_iht, n_cdo = patch_es1_idcode(buf)
    args.output_bin.write_bytes(buf)
    print(
        f"[VHK158-ES1] Patched {args.input_bin} -> {args.output_bin} "
        f"(IHT headers={n_iht}, CDO words={n_cdo}, 0x{PROD_IDCODE:08x} -> 0x{ES1_IDCODE:08x})"
    )


if __name__ == "__main__":
    main()
