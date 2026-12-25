#!/usr/bin/env python3
"""Parallel Per-Module + Full-Chip TSMC 28 nm Synopsys DC Synthesis Orchestrator.

Strategy (modeled after Dandelion-2026):
  - Wave 1 (parallel): Leaf & array building blocks (OSRow, ActivationUnit, NormUnit,
    BilinearUnit, VectorALU, LSHHashUnit, FSDRCache, SAESClassifier, SAESAggregator,
    GGUPE, ConfigRegs, DRAMInterface, PipelineController, WeightBuffer, FeatureBuffer, TileBuffer)
  - Wave 2 (parallel): Composite subsystems reusing mapped Wave-1 DDCs (MMCU reusing
    OSRow x48 + ActivationUnit, FSDRSubsystem reusing LSHHashUnit + FSDRCache,
    GGUArray reusing GGUPE, TileEngine reusing FSDRSubsystem + SAESClassifier + SAESAggregator)
  - Wave 3: Full-chip ScarfTop assembly linking all mapped DDCs + real TSMC 28 nm SRAM macros

Zero-tolerance timing audit: captures ALL violating paths (even -0.001 ns!) per module
and full-chip ScarfTop, writing structured PPA & timing results to results/dc_28nm_summary.json.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
SYNTH_ROOT = ROOT / "synth"
SPLIT_DIR = ROOT / "chisel" / "generated_split"
SRAM_SV = SYNTH_ROOT / "rtl" / "scarf_sram_tsmc28.sv"
OUT_DIR = SYNTH_ROOT / "build" / "dc_28nm"
RESULTS_DIR = ROOT / "results"

DC_SHELL = "/opt/eda/dc/syn/2026.03-SP1/bin/dc_shell"


def _eda_env() -> Dict[str, str]:
    env = os.environ.copy()
    env.setdefault("SNPSLMD_LICENSE_FILE", "27000@127.0.0.1")
    env.setdefault("SYNOPSYS_LC_ROOT", "/opt/eda/lc/lc/2026.03-SP1")
    env["SCARF_SYNTH_ROOT"] = str(SYNTH_ROOT)
    env["SCARF_SYNTH_OUT"] = str(OUT_DIR)
    return env


def _sv(names: List[str]) -> List[str]:
    out = []
    for n in names:
        p = SRAM_SV if n == "@SRAM" else (SPLIT_DIR / n)
        if not p.is_file():
            raise FileNotFoundError(f"Missing SV input: {p}")
        out.append(str(p))
    return out


def _parse_qor_and_reports(mod_dir: Path) -> Dict[str, object]:
    qor_txt = (mod_dir / "qor.rpt").read_text(errors="ignore") if (mod_dir / "qor.rpt").is_file() else ""
    area_txt = (mod_dir / "area.rpt").read_text(errors="ignore") if (mod_dir / "area.rpt").is_file() else ""
    pwr_txt = (mod_dir / "power.rpt").read_text(errors="ignore") if (mod_dir / "power.rpt").is_file() else ""
    viol_txt = (mod_dir / "setup_all_violators.rpt").read_text(errors="ignore") if (mod_dir / "setup_all_violators.rpt").is_file() else ""
    hold_txt = (mod_dir / "hold_all_violators.rpt").read_text(errors="ignore") if (mod_dir / "hold_all_violators.rpt").is_file() else ""
    top50_txt = (mod_dir / "setup_top50.rpt").read_text(errors="ignore") if (mod_dir / "setup_top50.rpt").is_file() else ""

    def _f(pat: str, txt: str, default: float = 0.0) -> float:
        m = re.search(pat, txt)
        return float(m.group(1)) if m else default

    def _i(pat: str, txt: str, default: int = 0) -> int:
        m = re.search(pat, txt)
        return int(m.group(1)) if m else default

    # Worst setup slack (from setup_top50.rpt or qor.rpt)
    slacks = [float(x) for x in re.findall(r"slack \((?:MET|VIOLATED)\)\s+([+-]?\d+\.\d+)", top50_txt)]
    wns = min(slacks) if slacks else _f(r"Critical Path Slack:\s+([+-]?\d+\.\d+)", qor_txt, 0.0)
    viol_slacks = [float(x) for x in re.findall(r"slack \(VIOLATED\)\s+([+-]?\d+\.\d+)", viol_txt)]
    hold_viols = [float(x) for x in re.findall(r"slack \(VIOLATED\)\s+([+-]?\d+\.\d+)", hold_txt)]

    # Extract worst path startpoint/endpoint if violated
    worst_start = ""
    worst_end = ""
    m_sp = re.search(r"Startpoint:\s+(\S+)", top50_txt)
    m_ep = re.search(r"Endpoint:\s+(\S+)", top50_txt)
    if m_sp:
        worst_start = m_sp.group(1)
    if m_ep:
        worst_end = m_ep.group(1)

    total_area_um2 = _f(r"Total cell area:\s+(\d+\.\d+)", area_txt)
    comb_area_um2 = _f(r"Combinational area:\s+(\d+\.\d+)", area_txt)
    seq_area_um2 = _f(r"Noncombinational area:\s+(\d+\.\d+)", area_txt)
    macro_area_um2 = _f(r"Macro/Black Box area:\s+(\d+\.\d+)", area_txt)

    # Power parsing from `report_power -hierarchy` (units: Switch/Int/Total in mW, Leak in nW)
    dyn_mw = 0.0
    leak_mw = 0.0
    tot_mw = 0.0
    m_pwr = re.search(
        r"Hierarchy\s+Power\s+Power\s+Power\s+Power\s+%\s*\n-+\s*\n\S+\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)",
        pwr_txt,
    )
    if m_pwr:
        sw_mw = float(m_pwr.group(1))
        int_mw = float(m_pwr.group(2))
        leak_nw = float(m_pwr.group(3))
        tot_mw = float(m_pwr.group(4))
        dyn_mw = sw_mw + int_mw
        leak_mw = leak_nw * 1e-6
    else:
        for label, attr in (("Total Dynamic Power", "dyn"), ("Cell Leakage Power", "leak")):
            m = re.search(rf"{label}\s*=\s*([0-9.eE+-]+)\s*(nW|uW|mW|W)", pwr_txt)
            if m:
                val = float(m.group(1)) * {"nW": 1e-6, "uW": 1e-3, "mW": 1.0, "W": 1e3}[m.group(2)]
                if attr == "dyn":
                    dyn_mw = val
                else:
                    leak_mw = val
        tot_mw = dyn_mw + leak_mw

    return {
        "wns_ns": round(wns, 4),
        "tns_ns": round(sum(viol_slacks), 4),
        "setup_viol_count": len(viol_slacks),
        "hold_viol_count": len(hold_viols),
        "worst_startpoint": worst_start,
        "worst_endpoint": worst_end,
        "total_area_um2": round(total_area_um2, 2),
        "total_area_mm2": round(total_area_um2 / 1e6, 5),
        "comb_area_um2": round(comb_area_um2, 2),
        "seq_area_um2": round(seq_area_um2, 2),
        "macro_area_um2": round(macro_area_um2, 2),
        "dynamic_power_mw": round(dyn_mw, 4),
        "leakage_power_mw": round(leak_mw, 4),
        "total_power_mw": round(tot_mw, 4),
        "met_timing": (wns >= 0.0 and len(viol_slacks) == 0 and len(hold_viols) == 0),
    }


def _sv_fingerprint(sv_list: List[str], child_ddcs: Dict[str, Path], mhz: float) -> str:
    h = hashlib.sha256()
    h.update(f"mhz={mhz}\0".encode())
    for p in sorted(sv_list):
        data = re.sub(rb"//[^\r\n]*", b"", Path(p).read_bytes())
        h.update(Path(p).name.encode() + b"\0" + data + b"\0")
    for k in sorted(child_ddcs.keys()):
        p = child_ddcs[k]
        h.update(f"{k}:{p.stat().st_size}:{int(p.stat().st_mtime)}\0".encode())
    return h.hexdigest()


def _run_dc_module(
    name: str,
    sv_list: List[str],
    child_ddcs: Dict[str, Path],
    mhz: float,
    cores: int,
    extra_dbs: Tuple[str, str] = ("", ""),
    reuse: bool = False,
) -> Tuple[str, Dict[str, object]]:
    mod_dir = OUT_DIR / "modules" / name
    mod_dir.mkdir(parents=True, exist_ok=True)
    log_path = mod_dir / "dc.log"
    ddc_path = mod_dir / "mapped.ddc"
    fp_path = mod_dir / "inputs.sha256"
    fp = _sv_fingerprint(sv_list, child_ddcs, mhz)

    # Content-hash DDC reuse (like Dandelion-2026!): skips already-closed unchanged modules in 0.0s!
    if reuse and ddc_path.is_file() and (mod_dir / "qor.rpt").is_file() and fp_path.is_file():
        prev = _parse_qor_and_reports(mod_dir)
        saved_fp = fp_path.read_text().strip()
        if prev["met_timing"] and saved_fp == fp:
            prev["wall_sec"] = 0.0
            prev["ddc"] = str(ddc_path)
            prev["reused"] = True
            return name, prev

    env = _eda_env()
    env["MOD_NAME"] = name
    env["MOD_OUT"] = str(mod_dir)
    env["MOD_SVS"] = " ".join(sv_list)
    env["MOD_CORES"] = str(cores)
    env["SCARF_MHZ"] = str(mhz)
    env["CHILD_DDCS"] = " ".join(f"{k}={v}" for k, v in child_ddcs.items())
    if extra_dbs[0]:
        env["SCARF_EXTRA_SETUP_DBS"] = extra_dbs[0]
        env["SCARF_EXTRA_HOLD_DBS"] = extra_dbs[1]

    t0 = time.monotonic()
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.run(
            [DC_SHELL, "-no_gui", "-f", str(SYNTH_ROOT / "tcl" / "synth_module.tcl")],
            env=env,
            stdout=lf,
            stderr=subprocess.STDOUT,
        )
    dt = time.monotonic() - t0
    if proc.returncode != 0:
        tail = "\n".join(log_path.read_text(errors="ignore").splitlines()[-25:])
        raise RuntimeError(f"DC synthesis failed for {name} (rc={proc.returncode}):\n{tail}")

    stats = _parse_qor_and_reports(mod_dir)
    stats["wall_sec"] = round(dt, 1)
    stats["ddc"] = str(mod_dir / "mapped.ddc")
    if stats["met_timing"]:
        fp_path.write_text(fp, encoding="utf-8")
    return name, stats


def _run_dc_top(
    child_ddcs: Dict[str, Path],
    top_svs: List[str],
    mhz: float,
    cores: int,
    extra_dbs: Tuple[str, str] = ("", ""),
) -> Dict[str, object]:
    top_dir = OUT_DIR / "top"
    top_dir.mkdir(parents=True, exist_ok=True)
    log_path = top_dir / "dc.log"

    env = _eda_env()
    env["TOP_OUT"] = str(top_dir)
    env["TOP_SVS"] = " ".join(top_svs)
    env["TOP_CORES"] = str(cores)
    env["SCARF_MHZ"] = str(mhz)
    env["CHILD_DDCS"] = " ".join(f"{k}={v}" for k, v in child_ddcs.items())
    if extra_dbs[0]:
        env["SCARF_EXTRA_SETUP_DBS"] = extra_dbs[0]
        env["SCARF_EXTRA_HOLD_DBS"] = extra_dbs[1]

    t0 = time.monotonic()
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.run(
            [DC_SHELL, "-no_gui", "-f", str(SYNTH_ROOT / "tcl" / "synth_top.tcl")],
            env=env,
            stdout=lf,
            stderr=subprocess.STDOUT,
        )
    dt = time.monotonic() - t0
    if proc.returncode != 0:
        tail = "\n".join(log_path.read_text(errors="ignore").splitlines()[-30:])
        raise RuntimeError(f"DC top-level synthesis failed (rc={proc.returncode}):\n{tail}")

    stats = _parse_qor_and_reports(top_dir)
    stats["wall_sec"] = round(dt, 1)
    log_txt = log_path.read_text(errors="ignore")
    m_aud = re.search(r"SCARF_TOP_AUDIT gtech=(\d+) sram256=(\d+) sram_sp2k=(\d+) sram_sp4k=(\d+)", log_txt)
    if m_aud:
        stats["gtech_cells"] = int(m_aud.group(1))
        stats["sram_dp256_macros"] = int(m_aud.group(2))
        stats["sram_sp2048_macros"] = int(m_aud.group(3))
        stats["sram_sp4096_macros"] = int(m_aud.group(4))
    return stats


def run_synthesis(
    mhz: float = 1000.0,
    jobs: int = 8,
    cores_per_job: int = 4,
    use_lvt: bool = False,
    reuse: bool = True,
) -> Dict[str, object]:
    """Run staged parallel TSMC 28 nm DC synthesis across all SCARF modules + ScarfTop."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    extra_dbs = ("", "")
    lvt_setup = SYNTH_ROOT / "build" / "lib" / "tcbn28lvt_ssg0p81v125c.db"
    lvt_hold = SYNTH_ROOT / "build" / "lib" / "tcbn28lvt_ffg0p99vm40c.db"
    if use_lvt and lvt_setup.is_file() and lvt_hold.is_file():
        extra_dbs = (str(lvt_setup), str(lvt_hold))
        print("[dc-28nm] Multi-VT enabled: SVT + LVT (ssg0p81v125c / ffg0p99vm40c)")
    else:
        print("[dc-28nm] Library: TSMC 28 nm HPC+ SVT (ssg0p81v125c / ffg0p99vm40c) + compiled SRAM macros")

    t_all = time.monotonic()
    results: Dict[str, Dict[str, object]] = {}

    # Wave 1: All independent leaf & array-row blocks in parallel!
    wave1 = {
        "OSRow":              (["OSPE.sv", "OSRow.sv"], {}),
        "ActivationUnit":     (["ActivationLane.sv", "ActivationUnit.sv"], {}),
        "NormUnit":           (["RecipApprox_2.sv", "NormUnit.sv"], {}),
        "BilinearUnit":       (["BilinearSampler.sv", "BilinearUnit.sv"], {}),
        "VectorALU":          (["IterDivider_1.sv", "VectorALU.sv"], {}),
        "LSHHashUnit":        (["LSHHashUnit.sv"], {}),
        "FSDRCache":          (["FSDRCache.sv"], {}),
        "SAESClassifier":     (["SAESClassifier.sv"], {}),
        "SAESAggregator":     (["ExpNegLUT64.sv", "RecipApprox_1.sv", "SAESAggregator.sv"], {}),
        "PositionCalc":       (["PositionCalc.sv"], {}),
        "CovBuilder":         (["CovBuilder.sv"], {}),
        "SHOPGenerator":      (["SHOPGenerator.sv"], {}),
        "ConfigRegs":         (["ConfigRegs.sv"], {}),
        "DRAMInterface":      (["DRAMInterface.sv"], {}),
        "PipelineController": (["PipelineController.sv"], {}),
        "WeightBuffer":       (["@SRAM", "WeightBuffer.sv"], {}),
        "FeatureBuffer":      (["@SRAM", "FeatureBuffer.sv"], {}),
        "TileBuffer":         (["@SRAM", "TileBuffer.sv"], {}),
    }

    print(f"[dc-28nm] Wave 1: Synthesizing {len(wave1)} leaf modules in parallel @ {mhz:.0f} MHz (jobs={jobs}x{cores_per_job}c)...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        futs = {
            pool.submit(_run_dc_module, name, _sv(svs), {}, mhz, cores_per_job, extra_dbs, reuse): name
            for name, (svs, _) in wave1.items()
        }
        for fut in concurrent.futures.as_completed(futs):
            name, st = fut.result()
            results[name] = st
            flag = "PASS" if st["met_timing"] else f"VIOL({st['setup_viol_count']}s/{st['hold_viol_count']}h)"
            print(
                f"  [W1] {name:20s} WNS={st['wns_ns']:+7.4f}ns  "
                f"Area={st['total_area_mm2']:.4f}mm2  Pwr={st['total_power_mw']:7.2f}mW  "
                f"[{st['wall_sec']:5.1f}s] {flag}",
                flush=True,
            )

    def ddc(n: str) -> Path:
        return Path(str(results[n]["ddc"]))

    # Wave 2: Composite subsystems reusing Wave-1 mapped DDCs!
    wave2_a = {
        "MMCU": (
            ["IterDivider.sv", "MMCU.sv"],
            {"OSRow": ddc("OSRow"), "ActivationUnit": ddc("ActivationUnit")},
        ),
        "FSDRSubsystem": (
            ["FSDRLocalDepthValidity.sv", "RecipApprox.sv", "FSDRSubsystem.sv"],
            {"LSHHashUnit": ddc("LSHHashUnit"), "FSDRCache": ddc("FSDRCache")},
        ),
        "GGUPE": (
            ["GGUPE.sv"],
            {
                "PositionCalc": ddc("PositionCalc"),
                "CovBuilder": ddc("CovBuilder"),
                "SHOPGenerator": ddc("SHOPGenerator"),
            },
        ),
    }

    print(f"[dc-28nm] Wave 2a: Synthesizing {len(wave2_a)} composite units (MMCU/FSDR/GGUPE) in parallel...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futs = {
            pool.submit(_run_dc_module, name, _sv(svs), kids, mhz, max(4, cores_per_job), extra_dbs, reuse): name
            for name, (svs, kids) in wave2_a.items()
        }
        for fut in concurrent.futures.as_completed(futs):
            name, st = fut.result()
            results[name] = st
            flag = "PASS" if st["met_timing"] else f"VIOL({st['setup_viol_count']}s/{st['hold_viol_count']}h)"
            print(
                f"  [W2a] {name:19s} WNS={st['wns_ns']:+7.4f}ns  "
                f"Area={st['total_area_mm2']:.4f}mm2  Pwr={st['total_power_mw']:7.2f}mW  "
                f"[{st['wall_sec']:5.1f}s] {flag}",
                flush=True,
            )

    # Wave 2b: GGUArray + TileEngine in parallel!
    wave2_b = {
        "GGUArray": (
            ["@SRAM", "ram_4x47.sv", "Queue4_GGUJobHeader.sv", "GGUArray.sv"],
            {"GGUPE": ddc("GGUPE")},
        ),
        "TileEngine": (
            ["@SRAM", "probeBankMem_8x256.sv", "RecipApprox_2.sv", "TileEngine.sv"],
            {
                "FSDRSubsystem": ddc("FSDRSubsystem"),
                "SAESClassifier": ddc("SAESClassifier"),
                "SAESAggregator": ddc("SAESAggregator"),
            },
        ),
    }
    print("[dc-28nm] Wave 2b: Synthesizing GGUArray & TileEngine in parallel...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futs = {
            pool.submit(_run_dc_module, name, _sv(svs), kids, mhz, 8, extra_dbs, reuse): name
            for name, (svs, kids) in wave2_b.items()
        }
        for fut in concurrent.futures.as_completed(futs):
            name, st = fut.result()
            results[name] = st
            flag = "PASS" if st["met_timing"] else f"VIOL({st['setup_viol_count']}s/{st['hold_viol_count']}h)"
            print(
                f"  [W2b] {name:19s} WNS={st['wns_ns']:+7.4f}ns  "
                f"Area={st['total_area_mm2']:.4f}mm2  Pwr={st['total_power_mw']:7.2f}mW  "
                f"[{st['wall_sec']:5.1f}s] {flag}",
                flush=True,
            )

    # Wave 3: Full-Chip ScarfTop Assembly
    print("[dc-28nm] Wave 3: Full-Chip ScarfTop assembly & exhaustive timing sign-off...")
    top_children = {
        n: ddc(n)
        for n in (
            "ConfigRegs", "PipelineController", "TileEngine", "MMCU",
            "BilinearUnit", "VectorALU", "NormUnit", "GGUArray",
            "WeightBuffer", "FeatureBuffer", "TileBuffer", "DRAMInterface",
        )
    }
    top_st = _run_dc_top(top_children, _sv(["ScarfTop.sv"]), mhz, 12, extra_dbs)
    results["ScarfTop"] = top_st
    flag = "PASS" if top_st["met_timing"] else f"VIOL({top_st['setup_viol_count']}s/{top_st['hold_viol_count']}h)"
    print(
        f"  [TOP] {'ScarfTop':19s} WNS={top_st['wns_ns']:+7.4f}ns  "
        f"Area={top_st['total_area_mm2']:.4f}mm2  Pwr={top_st['total_power_mw']:7.2f}mW  "
        f"SP4K={top_st.get('sram_sp4096_macros',0)} SP2K={top_st.get('sram_sp2048_macros',0)} DP256={top_st.get('sram_dp256_macros',0)}  "
        f"[{top_st['wall_sec']:5.1f}s] {flag}",
        flush=True,
    )

    total_wall = round(time.monotonic() - t_all, 1)
    all_met = all(bool(v["met_timing"]) for v in results.values())
    summary = {
        "tech": "TSMC 28nm HPC+ (ssg0p81v125c / ffg0p99vm40c)",
        "target_mhz": mhz,
        "use_lvt": use_lvt,
        "all_modules_closed": all_met,
        "total_wall_sec": total_wall,
        "modules": results,
    }
    out_json = RESULTS_DIR / "dc_28nm_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[dc-28nm] Summary saved -> {out_json.relative_to(ROOT)} (all_closed={all_met}, wall={total_wall:.1f}s)")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mhz", type=float, default=1000.0)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--cores", type=int, default=4)
    ap.add_argument("--lvt", action="store_true")
    ap.add_argument("--no-reuse", action="store_true")
    args = ap.parse_args()
    run_synthesis(mhz=args.mhz, jobs=args.jobs, cores_per_job=args.cores, use_lvt=args.lvt, reuse=not args.no_reuse)
