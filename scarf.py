#!/usr/bin/env python3
"""SCARF — Single Unified Entry Point for Chisel RTL Build, Verification, Simulation, Synthesis, FPGA, and Plotting.

Commands:
  build      Elaborate Chisel RTL -> SystemVerilog, lint, and compile Verilator simulator
  test       Run ChiselTest unit tests + end-to-end Verilator functional verification
  run        Execute one (model, dataset, mode) pair through real Verilator RTL
  benchmark  Execute full 3 models x 3 datasets x 4 ablation modes (+ multi-dataset sensitivity)
  synth      Run parallel TSMC 28 nm 1 GHz Synopsys DC bottom-up synthesis & timing closure
  fpga       Emit Virtex UltraScale+ 100 MHz FPGA RTL, lint-check, and invoke Vivado batch flow
  plot       Generate all publication-quality Golden-Ratio figures and architecture diagrams
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent
CHISEL_DIR = ROOT / "chisel"
SIM_DIR = ROOT / "sim"
BUILD_DIR = SIM_DIR / "build"
RESULTS_DIR = ROOT / "results"
PAPER_REF_PATH = ROOT / "workloads" / "paper_reference" / "expected_results.json"

MODELS = ("transplat", "mvsplat", "depthsplat")
DATASETS = ("re10k", "acid", "dl3dv")
MODES = {
    "vanilla": (False, False),
    "fsdr":    (True,  False),
    "saes":    (False, True),
    "scarf":   (True,  True),
}

CLOCK_HZ = 1_000_000_000.0  # 1 GHz 28 nm ASIC target


def _java_env() -> Dict[str, str]:
    env = os.environ.copy()
    jdk17 = Path("/usr/lib/jvm/java-1.17.0-openjdk-amd64")
    if jdk17.is_dir():
        env["JAVA_HOME"] = str(jdk17)
        env["PATH"] = f"{jdk17 / 'bin'}:{env.get('PATH', '')}"
    return env


def _sim_binary(fsdr_cache: int = 32) -> Path:
    return BUILD_DIR / f"c{fsdr_cache}" / "VScarfTop"


def cmd_build(fsdr_cache: int = 32, split_verilog: bool = False) -> Path:
    """Elaborate Chisel ScarfTop -> SystemVerilog -> optimized Verilator C++ binary."""
    sv_dir = CHISEL_DIR / (f"generated_c{fsdr_cache}" if fsdr_cache != 32 else "generated")
    sv_file = sv_dir / "ScarfTop.sv"

    print(f"[build] Elaborating Chisel ScarfTop (FSDR_CAM={fsdr_cache}) -> {sv_dir}")
    sbt_cmd = f"runMain scarf.VerilogEmitter --fsdr-cache {fsdr_cache} --out {sv_dir.name}"
    subprocess.run(["sbt", sbt_cmd], cwd=CHISEL_DIR, env=_java_env(), check=True)

    lines = sum(1 for _ in sv_file.open("r", encoding="utf-8"))
    size_kb = sv_file.stat().st_size / 1024.0
    print(f"[build] Generated {sv_file.relative_to(ROOT)}: {lines:,} lines ({size_kb:.1f} KB)")

    print("[build] Verilator lint check...")
    subprocess.run(
        ["verilator", "--lint-only", "-Wno-fatal", "--top-module", "ScarfTop", str(sv_file)],
        check=True,
    )

    mdir = BUILD_DIR / f"c{fsdr_cache}"
    mdir.mkdir(parents=True, exist_ok=True)
    jobs = min(os.cpu_count() or 8, 16)
    print(f"[build] Compiling high-speed Verilator C++ simulator (-O3 -march=native, -j{jobs})...")
    t0 = time.monotonic()
    subprocess.run(
        [
            "verilator",
            "--cc", str(sv_file),
            "--top-module", "ScarfTop",
            "--exe", str(SIM_DIR / "scarf_sim.cpp"),
            "--build", "-j", str(jobs),
            "-Mdir", str(mdir),
            "-O3",
            "--x-assign", "fast",
            "--x-initial", "fast",
            "--noassert",
            "-Wno-fatal",
            "-MAKEFLAGS", "OPT_FAST=-O3",
            "-CFLAGS", f"-std=c++17 -O3 -march=native -I{SIM_DIR}",
        ],
        check=True,
    )
    dt = time.monotonic() - t0
    exe = _sim_binary(fsdr_cache)
    print(f"[build] Ready: {exe.relative_to(ROOT)} (built in {dt:.1f}s)")
    return exe


def run_single_rtl(
    model: str,
    dataset: str,
    mode: str,
    *,
    fsdr_cache: int = 32,
    fsdr_hamming: int = 3,
    saes_feat_thresh: float = 0.20,
    saes_depth_thresh: float = 0.10,
    saes_l1_anchors: int = 8,
    scale_div: int = 1,
    input_npz: Optional[Path] = None,
    dump_gaussians: Optional[Path] = None,
    work_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Compile workload and execute one complete Verilator RTL simulation."""
    from workloads.datasets import DATASET_SPECS, load_or_generate_scene
    from workloads.isa import ADDR_GAUSS_OUT_BASE, pack_dram_image, write_mmio_config
    from workloads.models import compile_model_program

    exe = _sim_binary(fsdr_cache)
    if not exe.is_file():
        raise FileNotFoundError(f"Missing simulator binary {exe}. Run `python3 scarf.py build` first.")

    fsdr_en, saes_en = MODES[mode]
    scene = load_or_generate_scene(dataset, model, input_npz=input_npz, scale_div=scale_div)
    insts, meta = compile_model_program(model, scene.image_h, scene.image_w, num_views=scene.num_views)

    cleanup = work_dir is None
    if work_dir is None:
        tmp = tempfile.TemporaryDirectory(prefix=f"scarf_{model}_{dataset}_{mode}_")
        wdir = Path(tmp.name)
    else:
        tmp = None
        wdir = work_dir
        wdir.mkdir(parents=True, exist_ok=True)

    try:
        dram_bin = wdir / "dram.bin"
        mmio_cfg = wdir / "mmio.cfg"
        pack_info = pack_dram_image(
            insts,
            scene.depth_cands_q8_8,
            scene.tile_ref_feats_q4_12,
            scene.tgt_feats_q4_12,
            dram_bin,
        )
        write_mmio_config(
            mmio_cfg,
            inst_count=len(insts),
            fsdr_enabled=fsdr_en,
            saes_enabled=saes_en,
            fsdr_hamming_thresh=fsdr_hamming,
            saes_feat_var_thresh=saes_feat_thresh,
            saes_depth_std_thresh=saes_depth_thresh,
            saes_l1_anchors=saes_l1_anchors,
            tile_unet_k=meta["tile_unet_k"],
            tile_s3_head_k=meta["tile_s3_head_k"],
            tile_s3_head_n=meta["tile_s3_head_n"],
            sh_degree=meta["sh_degree"],
            num_views=meta["num_views"],
            fx=float(scene.image_w),
            fy=float(scene.image_h),
            cx=float(scene.image_w) / 2.0,
            cy=float(scene.image_h) / 2.0,
        )

        cmd = [str(exe), "--dram-bin", str(dram_bin), "--mmio-cfg", str(mmio_cfg)]
        if dump_gaussians is not None:
            beats_per_g = 3 if meta["sh_degree"] <= 2 else (5 if meta["sh_degree"] == 3 else 6)
            dump_bytes = meta["total_tiles"] * 16 * beats_per_g * 32
            cmd.extend([
                "--dump-out", str(dump_gaussians),
                "--dump-addr", hex(ADDR_GAUSS_OUT_BASE),
                "--dump-bytes", str(dump_bytes),
            ])

        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        raw = json.loads(proc.stdout.strip().splitlines()[-1])
    finally:
        if cleanup and tmp is not None:
            tmp.cleanup()

    # Derive standard architecture metrics from hardware RTL counters
    total_cyc = max(1, int(raw["total_cycles"]))
    s1_cyc = int(raw["s1_cycles"])
    s2_cyc = int(raw["s2_cycles"])
    s3_cyc = int(raw["s3_cycles"])
    s4_cyc = int(raw["s4_tail_cycles"])

    latency_ms = total_cyc / CLOCK_HZ * 1e3
    fps = CLOCK_HZ / total_cyc

    fsdr_q = int(raw["fsdr_queries"])
    fsdr_h = int(raw["fsdr_hits"])
    cands_full = max(1, int(raw["fsdr_cands_full"]))
    cands_exec = int(raw["fsdr_cands_exec"])
    tiles_tot = max(1, int(raw["saes_tiles_total"]))
    g_base = max(1, int(raw["gaussians_baseline"]))
    g_emit = int(raw["gaussians_emitted"])
    dram_reqs = max(1, int(raw["dram_row_hits"]) + int(raw["dram_row_empty_miss"]) + int(raw["dram_row_conflicts"]))

    return {
        "model": model,
        "dataset": dataset,
        "mode": mode,
        "fsdr_cache_entries": fsdr_cache,
        "fsdr_hamming_thresh": fsdr_hamming,
        "saes_feat_var_thresh": saes_feat_thresh,
        "saes_depth_std_thresh": saes_depth_thresh,
        "workload": meta,
        "pack_info": pack_info,
        "rtl": raw,
        "metrics": {
            "total_cycles": total_cyc,
            "latency_ms_1ghz": round(latency_ms, 4),
            "throughput_inf_s": round(fps, 4),
            "s1_cycles": s1_cyc,
            "s2_cycles": s2_cyc,
            "s3_cycles": s3_cyc,
            "s4_tail_cycles": s4_cyc,
            "mmcu_util_s1": round(raw["mmcu_active_s1"] / max(1, raw.get("mmcu_busy_s1", s1_cyc)), 4),
            "mmcu_util_s2": round(raw["mmcu_active_s2"] / max(1, raw.get("mmcu_busy_s2", s2_cyc)), 4),
            "mmcu_util_s3": round(raw["mmcu_active_s3"] / max(1, raw.get("mmcu_busy_s3", s3_cyc)), 4),
            "ggu_overlap_ratio": round(raw["ggu_overlapped_cycles"] / max(1, raw["ggu_active_cycles"]), 4),
            "fsdr_guided_rate": round(fsdr_h / max(1, fsdr_q), 4),
            "fsdr_cands_saved_ratio": round(1.0 - (cands_exec / cands_full), 4),
            "saes_l0_rate": round(raw["saes_l0_tiles"] / tiles_tot, 4),
            "saes_l1_rate": round(raw["saes_l1_tiles"] / tiles_tot, 4),
            "saes_full_rate": round(raw["saes_full_tiles"] / tiles_tot, 4),
            "gaussians_saved_ratio": round(1.0 - (g_emit / g_base), 4),
            "dram_read_mb": round(raw["dram_read_bytes"] / (1024.0 * 1024.0), 4),
            "dram_write_mb": round(raw["dram_write_bytes"] / (1024.0 * 1024.0), 4),
            "dram_total_mb": round((raw["dram_read_bytes"] + raw["dram_write_bytes"]) / (1024.0 * 1024.0), 4),
            "dram_row_hit_rate": round(raw["dram_row_hits"] / dram_reqs, 4),
            "sim_kcycles_per_sec": round(raw["sim_kcycles_per_sec"], 1),
            "wall_seconds": round(raw["wall_seconds"], 3),
        },
        "depth_range": float(DATASET_SPECS[dataset].far_depth - DATASET_SPECS[dataset].near_depth),
    }


def _geomean(vals: List[float]) -> float:
    pos = [v for v in vals if v > 0]
    return math.exp(sum(math.log(v) for v in pos) / len(pos)) if pos else 0.0


def cmd_test() -> None:
    """Run ChiselTest unit tests + end-to-end Verilator functional smoke test."""
    print("[test] Running ChiselTest unit suite...")
    subprocess.run(["sbt", "test"], cwd=CHISEL_DIR, env=_java_env(), check=True)

    if not _sim_binary(32).is_file():
        cmd_build(32)

    print("[test] Running end-to-end Verilator functional verification (4 modes, parallel)...")
    with tempfile.TemporaryDirectory(prefix="scarf_e2e_test_") as td:
        tdir = Path(td)
        res = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futs = {
                mode: pool.submit(
                    run_single_rtl, "transplat", "acid", mode, scale_div=2,
                    dump_gaussians=(tdir / f"{mode}_gauss.bin"),
                )
                for mode in ("vanilla", "fsdr", "saes", "scarf")
            }
            for mode in ("vanilla", "fsdr", "saes", "scarf"):
                res[mode] = futs[mode].result()
                m = res[mode]["metrics"]
                print(
                    f"  {mode:8s}: cycles={m['total_cycles']:>9,d}  "
                    f"FSDR_hit={m['fsdr_guided_rate']*100:5.1f}%  "
                    f"SAES_L0={m['saes_l0_rate']*100:5.1f}% L1={m['saes_l1_rate']*100:5.1f}%  "
                    f"DRAM={m['dram_total_mb']:.3f}MB  "
                    f"sim={m['sim_kcycles_per_sec']:.1f} kcyc/s"
                )

        # Strict functional assertions
        assert res["vanilla"]["rtl"]["fsdr_hits"] == 0
        assert res["vanilla"]["rtl"]["saes_l0_tiles"] == 0
        assert res["fsdr"]["rtl"]["fsdr_hits"] > 0
        assert (res["saes"]["rtl"]["saes_l0_tiles"] + res["saes"]["rtl"]["saes_l1_tiles"]) > 0
        assert res["scarf"]["metrics"]["total_cycles"] < res["fsdr"]["metrics"]["total_cycles"]
        assert res["scarf"]["metrics"]["total_cycles"] < res["saes"]["metrics"]["total_cycles"]
        assert res["fsdr"]["metrics"]["total_cycles"] < res["vanilla"]["metrics"]["total_cycles"]
        assert res["saes"]["metrics"]["total_cycles"] < res["vanilla"]["metrics"]["total_cycles"]
        assert res["scarf"]["metrics"]["dram_total_mb"] < res["vanilla"]["metrics"]["dram_total_mb"]
        assert res["scarf"]["rtl"]["ggu_overlapped_cycles"] > 0

        from workloads.reference import compare_rtl_quality
        q = compare_rtl_quality(
            tdir / "vanilla_gauss.bin",
            res["vanilla"]["rtl"]["gaussians_emitted"],
            tdir / "scarf_gauss.bin",
            res["scarf"]["rtl"]["gaussians_emitted"],
            res["scarf"]["workload"]["sh_degree"],
            res["scarf"]["depth_range"],
            image_w=res["scarf"]["workload"]["image_w"],
            image_h=res["scarf"]["workload"]["image_h"],
        )
        print(f"  Quality check (Vanilla vs SCARF): {json.dumps(q)}")
        assert q["base_gaussians"] > q["scarf_gaussians"] > 0
        assert q["matched_pixels"] == q["scarf_gaussians"]
        assert q["matched_depth_mae"] < 0.35
        assert q["depth_agree_rate"] > 0.70

    print("[test] ALL CHISEL & VERILATOR TESTS PASSED!")


def _render_markdown_report(
    records: Dict[str, Dict[str, Any]],
    quality: Dict[str, Dict[str, Any]],
    sensitivity: Optional[Dict[str, Any]],
    paper_ref: Optional[Dict[str, Any]],
) -> str:
    lines: List[str] = [
        "# SCARF Chisel RTL Simulation Report (3 Models × 3 Datasets)",
        "",
        "Every number below is measured directly from cycle-accurate Verilator simulation of",
        "`ScarfTop` (`48×48` MMCU, `32`-entry exact-LRU FSDR CAM, on-chip SAES classifier/aggregator,",
        "SRAM-backed pipelined GGU with `R_Regs` bypass, and cycle-accurate JEDEC LPDDR4X-4266 memory).",
        "All 4 configurations run the **identical compiled ISA binary and DRAM scene image**,",
        "differing solely in hardware register switches (`fsdr_en`, `saes_en`).",
        "",
        "## 1. End-to-End ASIC Performance & Ablation (1 GHz 28 nm Target)",
        "",
        "| Model | Dataset | Vanilla Cycles | SCARF Cycles | Vanilla (ms) | SCARF (ms) | SCARF (inf/s) | +FSDR Speedup | +SAES Speedup | SCARF Speedup | S2 Speedup | DRAM Red. |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    fsdr_sps, saes_sps, scarf_sps, s2_sps, dram_reds = [], [], [], [], []
    for ds in DATASETS:
        for mdl in MODELS:
            pair = f"{mdl}/{ds}"
            v = records[f"{pair}/vanilla"]["metrics"]
            f = records[f"{pair}/fsdr"]["metrics"]
            s = records[f"{pair}/saes"]["metrics"]
            c = records[f"{pair}/scarf"]["metrics"]
            sp_f = v["total_cycles"] / f["total_cycles"]
            sp_s = v["total_cycles"] / s["total_cycles"]
            sp_c = v["total_cycles"] / c["total_cycles"]
            sp_s2 = v["s2_cycles"] / max(1, c["s2_cycles"])
            d_red = (1.0 - c["dram_total_mb"] / max(1e-9, v["dram_total_mb"])) * 100.0
            fsdr_sps.append(sp_f)
            saes_sps.append(sp_s)
            scarf_sps.append(sp_c)
            s2_sps.append(sp_s2)
            dram_reds.append(d_red)
            lines.append(
                f"| {mdl} | {ds} | {v['total_cycles']:,} | {c['total_cycles']:,} | "
                f"{v['latency_ms_1ghz']:.2f} | {c['latency_ms_1ghz']:.2f} | {c['throughput_inf_s']:.2f} | "
                f"{sp_f:.2f}× | {sp_s:.2f}× | **{sp_c:.2f}×** | {sp_s2:.2f}× | {d_red:.1f}% |"
            )

    gm_f, gm_s, gm_c, gm_s2 = _geomean(fsdr_sps), _geomean(saes_sps), _geomean(scarf_sps), _geomean(s2_sps)
    avg_dred = sum(dram_reds) / len(dram_reds)
    lines.append(
        f"| **GeoMean** | **All 9** | — | — | — | — | — | **{gm_f:.2f}×** | **{gm_s:.2f}×** | "
        f"**{gm_c:.2f}×** | **{gm_s2:.2f}×** | **{avg_dred:.1f}%** |"
    )
    if paper_ref and "ablation" in paper_ref:
        pa = paper_ref["ablation"]
        lines.append(
            f"\n> Paper reference ASIC ablation GeoMean (for comparison only): "
            f"+FSDR = {pa['fsdr']:.2f}×, +SAES = {pa['saes']:.2f}×, SCARF = {pa['combined']:.2f}×."
        )

    lines.extend([
        "",
        "## 2. FSDR, SAES, MMCU Utilization, and Quality Verification (SCARF Mode)",
        "",
        "| Model | Dataset | FSDR Guided | Cands Saved | SAES L0 | SAES L1 | Gauss Saved | MMCU Util (S1/S2/S3) | GGU Overlap | DRAM RowHit | Depth PSNR (dB) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for ds in DATASETS:
        for mdl in MODELS:
            pair = f"{mdl}/{ds}"
            c = records[f"{pair}/scarf"]["metrics"]
            q = quality.get(pair, {})
            lines.append(
                f"| {mdl} | {ds} | {c['fsdr_guided_rate']*100:.1f}% | {c['fsdr_cands_saved_ratio']*100:.1f}% | "
                f"{c['saes_l0_rate']*100:.1f}% | {c['saes_l1_rate']*100:.1f}% | "
                f"{c['gaussians_saved_ratio']*100:.1f}% | "
                f"{c['mmcu_util_s1']*100:.0f}%/{c['mmcu_util_s2']*100:.0f}%/{c['mmcu_util_s3']*100:.0f}% | "
                f"{c['ggu_overlap_ratio']*100:.1f}% | {c['dram_row_hit_rate']*100:.1f}% | "
                f"{q.get('depth_fidelity_psnr_db', 0.0):.2f} |"
            )

    if sensitivity:
        lines.extend(["", "## 3. Hardware Sensitivity Sweeps (TranSplat × Re10K / ACID / DL3DV)", ""])
        if "hamming_thresh" in sensitivity:
            lines.append("### FSDR Hamming Threshold (`tau_h`)")
            lines.append("| Dataset | `tau_h` | Total Cycles | Throughput (inf/s) | FSDR Guided | DRAM Total (MB) |")
            lines.append("|---|---:|---:|---:|---:|---:|")
            for row in sensitivity["hamming_thresh"]:
                m = row["metrics"]
                lines.append(
                    f"| {row['dataset']} | {row['fsdr_hamming_thresh']} | {m['total_cycles']:,} | "
                    f"{m['throughput_inf_s']:.2f} | {m['fsdr_guided_rate']*100:.1f}% | {m['dram_total_mb']:.2f} |"
                )
        if "saes_feat_thresh" in sensitivity:
            lines.append("\n### SAES Feature Variance Threshold (`tau_f`)")
            lines.append("| Dataset | `tau_f` | Total Cycles | Throughput (inf/s) | SAES L0 | SAES L1 | Gauss Saved |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|")
            for row in sensitivity["saes_feat_thresh"]:
                m = row["metrics"]
                lines.append(
                    f"| {row['dataset']} | {row['saes_feat_var_thresh']:.2f} | {m['total_cycles']:,} | "
                    f"{m['throughput_inf_s']:.2f} | {m['saes_l0_rate']*100:.1f}% | "
                    f"{m['saes_l1_rate']*100:.1f}% | {m['gaussians_saved_ratio']*100:.1f}% |"
                )
        if "saes_depth_thresh" in sensitivity:
            lines.append("\n### SAES Depth Std Threshold (`tau_d`)")
            lines.append("| Dataset | `tau_d` | Total Cycles | Throughput (inf/s) | SAES L0 | SAES L1 | Gauss Saved |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|")
            for row in sensitivity["saes_depth_thresh"]:
                m = row["metrics"]
                lines.append(
                    f"| {row['dataset']} | {row['saes_depth_std_thresh']:.2f} | {m['total_cycles']:,} | "
                    f"{m['throughput_inf_s']:.2f} | {m['saes_l0_rate']*100:.1f}% | "
                    f"{m['saes_l1_rate']*100:.1f}% | {m['gaussians_saved_ratio']*100:.1f}% |"
                )
        if "fsdr_cache_size" in sensitivity:
            lines.append("\n### FSDR CAM Cache Size (`N` Entries — Real Synthesized RTL Variants)")
            lines.append("| Dataset | CAM Entries | Total Cycles | Throughput (inf/s) | FSDR Guided | DRAM Total (MB) |")
            lines.append("|---|---:|---:|---:|---:|---:|")
            for row in sensitivity["fsdr_cache_size"]:
                m = row["metrics"]
                lines.append(
                    f"| {row['dataset']} | {row['fsdr_cache_entries']} | {m['total_cycles']:,} | "
                    f"{m['throughput_inf_s']:.2f} | {m['fsdr_guided_rate']*100:.1f}% | {m['dram_total_mb']:.2f} |"
                )

    lines.append("")
    return "\n".join(lines)


def cmd_benchmark(jobs: int, scale_div: int, run_sensitivity: bool) -> None:
    """Execute full 3x3 model-dataset ablation matrix (+ optional sensitivity) in parallel."""
    if not _sim_binary(32).is_file():
        cmd_build(32)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    dump_dir = RESULTS_DIR / "gauss_dumps"
    dump_dir.mkdir(parents=True, exist_ok=True)

    tasks: List[Tuple[str, str, str, Optional[Path]]] = []
    for ds in DATASETS:
        for mdl in MODELS:
            for mode in ("vanilla", "fsdr", "saes", "scarf"):
                dump = dump_dir / f"{mdl}_{ds}_{mode}.bin" if mode in ("vanilla", "scarf") else None
                tasks.append((mdl, ds, mode, dump))

    print(f"[bench] Launching {len(tasks)} Verilator RTL simulations (workers={jobs}, scale_div={scale_div})...")
    t0 = time.monotonic()
    records: Dict[str, Dict[str, Any]] = {}

    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        futs = {
            pool.submit(run_single_rtl, mdl, ds, mode, scale_div=scale_div, dump_gaussians=dump): (mdl, ds, mode)
            for (mdl, ds, mode, dump) in tasks
        }
        done_cnt = 0
        for fut in concurrent.futures.as_completed(futs):
            mdl, ds, mode = futs[fut]
            rec = fut.result()
            key = f"{mdl}/{ds}/{mode}"
            records[key] = rec
            done_cnt += 1
            m = rec["metrics"]
            print(
                f"  [{done_cnt:2d}/{len(tasks)}] {key:24s} "
                f"cycles={m['total_cycles']:>10,d} ({m['latency_ms_1ghz']:6.2f} ms) "
                f"FSDR={m['fsdr_guided_rate']*100:4.1f}% "
                f"L0/L1={m['saes_l0_rate']*100:4.1f}%/{m['saes_l1_rate']*100:4.1f}% "
                f"DRAM={m['dram_total_mb']:6.2f}MB "
                f"[{m['wall_seconds']:.1f}s @ {m['sim_kcycles_per_sec']:.0f} kcyc/s]"
            )

    # Compare decoded RTL output Gaussians (Vanilla vs SCARF)
    from workloads.reference import compare_rtl_quality
    quality: Dict[str, Dict[str, Any]] = {}
    for ds in DATASETS:
        for mdl in MODELS:
            pair = f"{mdl}/{ds}"
            vrec = records[f"{pair}/vanilla"]
            crec = records[f"{pair}/scarf"]
            quality[pair] = compare_rtl_quality(
                dump_dir / f"{mdl}_{ds}_vanilla.bin",
                vrec["rtl"]["gaussians_emitted"],
                dump_dir / f"{mdl}_{ds}_scarf.bin",
                crec["rtl"]["gaussians_emitted"],
                crec["workload"]["sh_degree"],
                crec["depth_range"],
                image_w=crec["workload"]["image_w"],
                image_h=crec["workload"]["image_h"],
            )

    sensitivity: Optional[Dict[str, Any]] = None
    if run_sensitivity:
        print("[bench] Running multi-dataset hardware sensitivity sweeps (TranSplat × Re10K / ACID / DL3DV)...")
        sensitivity = {
            "hamming_thresh": [],
            "saes_feat_thresh": [],
            "saes_depth_thresh": [],
            "fsdr_cache_size": [],
        }
        # Ensure all 5 synthesized FSDR CAM RTL variants exist before parallel sweep
        for csz in (8, 16, 32, 64, 128):
            if not _sim_binary(csz).is_file():
                cmd_build(csz)

        with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
            h_futs = [
                pool.submit(run_single_rtl, "transplat", ds, "scarf", fsdr_hamming=h, scale_div=scale_div)
                for ds in DATASETS
                for h in (1, 2, 3, 4, 5)
            ]
            f_futs = [
                pool.submit(run_single_rtl, "transplat", ds, "scarf", saes_feat_thresh=tf, scale_div=scale_div)
                for ds in DATASETS
                for tf in (0.10, 0.20, 0.30, 0.40, 0.50)
            ]
            d_futs = [
                pool.submit(run_single_rtl, "transplat", ds, "scarf", saes_depth_thresh=td, scale_div=scale_div)
                for ds in DATASETS
                for td in (0.01, 0.05, 0.10, 0.20, 0.50)
            ]
            c_futs = [
                pool.submit(run_single_rtl, "transplat", ds, "scarf", fsdr_cache=csz, scale_div=scale_div)
                for ds in DATASETS
                for csz in (8, 16, 32, 64, 128)
            ]
            sensitivity["hamming_thresh"] = [f.result() for f in h_futs]
            sensitivity["saes_feat_thresh"] = [f.result() for f in f_futs]
            sensitivity["saes_depth_thresh"] = [f.result() for f in d_futs]
            sensitivity["fsdr_cache_size"] = [f.result() for f in c_futs]

    paper_ref = json.loads(PAPER_REF_PATH.read_text(encoding="utf-8")) if PAPER_REF_PATH.is_file() else None
    md = _render_markdown_report(records, quality, sensitivity, paper_ref)

    json_out = RESULTS_DIR / "benchmark_results.json"
    md_out = RESULTS_DIR / "benchmark_report.md"
    json_out.write_text(
        json.dumps({"records": records, "quality": quality, "sensitivity": sensitivity}, indent=2),
        encoding="utf-8",
    )
    md_out.write_text(md, encoding="utf-8")

    total_wall = time.monotonic() - t0
    print(f"\n[bench] Completed in {total_wall:.1f}s -> {md_out.relative_to(ROOT)} & {json_out.relative_to(ROOT)}")
    print("\n" + md)


def cmd_synth(mhz: float, jobs: int, cores: int, emit_rtl: bool) -> None:
    """Emit split SystemVerilog and run parallel TSMC 28 nm Synopsys DC synthesis."""
    if emit_rtl:
        print("[synth] Emitting split SystemVerilog -> chisel/generated_split/")
        subprocess.run(
            ["sbt", "runMain scarf.VerilogEmitter --split --out generated_split"],
            cwd=CHISEL_DIR,
            env=_java_env(),
            check=True,
        )
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "synth" / "run_dc_28nm.py"),
            "--mhz", str(mhz),
            "--jobs", str(jobs),
            "--cores", str(cores),
        ],
        cwd=ROOT,
        check=True,
    )


def cmd_fpga(run_vivado: bool, board: str = "vcu118", mhz: Optional[int] = None, jobs: int = 16, mem_target: str = "ddr4") -> None:
    """Emit full-scale 48x48 FPGA SoC RTL, lint-verify, and optionally invoke Vivado (VCU118 or VHK158)."""
    fpga_sv = CHISEL_DIR / "generated_fpga"
    if board == "vhk158":
        target_mhz = mhz if mhz is not None else 100
        wrapper_v = ROOT / "fpga" / "rtl" / "scarf_vhk158_soc_wrapper.v"
        top_mod = "scarf_vhk158_soc_wrapper"
        tcl_script = ROOT / "fpga" / "build_vhk158_soc.tcl"
        out_dir = ROOT / "fpga" / "build_vhk158"
    else:
        target_mhz = mhz if mhz is not None else 150
        wrapper_v = ROOT / "fpga" / "rtl" / "scarf_fpga_soc_wrapper.v"
        top_mod = "scarf_fpga_soc_wrapper"
        tcl_script = ROOT / "fpga" / "build_vcu118_soc.tcl"
        out_dir = ROOT / "fpga" / "build"

    print(f"[fpga] Emitting full-scale 48x48 {board.upper()} SoC RTL -> {fpga_sv.relative_to(ROOT)}")
    subprocess.run(
        ["sbt", "runMain scarf.VerilogEmitter --fpga --split --out generated_fpga"],
        cwd=CHISEL_DIR,
        env=_java_env(),
        check=True,
    )
    svs = sorted(str(p) for p in fpga_sv.glob("*.sv"))
    print(f"[fpga] Verilator lint check across {len(svs)} split FPGA modules + {top_mod}...")
    subprocess.run(
        ["verilator", "--lint-only", "-Wno-fatal", "--top-module", top_mod, str(wrapper_v), *svs],
        check=True,
    )
    print(f"[fpga] Lint PASS! {board.upper()} Complete SoC RTL + XDC + TCL + Host Driver ready.")
    if run_vivado:
        import shutil
        vivado = shutil.which("vivado")
        if not vivado:
            print("[fpga] NOTE: Full `vivado` synthesis/bitstream binary not found on PATH.")
            print("[fpga] On a host with full Vivado 2025.2 installed, run:")
            extra = f"FPGA_MEM_TARGET={mem_target} " if board == "vhk158" else ""
            print(f"       {extra}FPGA_MHZ={target_mhz} FPGA_JOBS={jobs} vivado -mode batch -source {tcl_script.relative_to(ROOT)}")
            return
        env = os.environ.copy()
        env.setdefault("FPGA_RTL_DIR", str(fpga_sv))
        env.setdefault("FPGA_OUT_DIR", str(out_dir))
        env["FPGA_MHZ"] = str(target_mhz)
        env["FPGA_JOBS"] = str(jobs)
        if board == "vhk158":
            env.setdefault("FPGA_MEM_TARGET", mem_target)
        subprocess.run(
            [vivado, "-mode", "batch", "-source", str(tcl_script)],
            cwd=ROOT,
            env=env,
            check=True,
        )


def cmd_plot(diagrams: bool) -> None:
    """Generate all Golden-Ratio publication plots (and optionally the BitGS-style GGU diagram)."""
    subprocess.run([sys.executable, str(ROOT / "plots" / "generate_plots.py")], cwd=ROOT, check=True)
    if diagrams:
        subprocess.run([sys.executable, str(ROOT / "plots" / "draw_bitgs_ggu.py")], cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="SCARF Unified Chisel RTL, Simulation, Synthesis, FPGA & Plotting CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build", help="Elaborate Chisel RTL and build Verilator simulator")
    p_build.add_argument("--fsdr-cache", type=int, default=32, choices=(8, 16, 32, 64, 128))

    sub.add_parser("test", help="Run ChiselTest unit suite and Verilator end-to-end verification")

    p_run = sub.add_parser("run", help="Run a single model-dataset-mode RTL simulation")
    p_run.add_argument("--model", required=True, choices=MODELS)
    p_run.add_argument("--dataset", required=True, choices=DATASETS)
    p_run.add_argument("--mode", default="scarf", choices=tuple(MODES.keys()))
    p_run.add_argument("--fsdr-cache", type=int, default=32, choices=(8, 16, 32, 64, 128))
    p_run.add_argument("--fsdr-hamming", type=int, default=3)
    p_run.add_argument("--saes-feat-thresh", type=float, default=0.20)
    p_run.add_argument("--saes-depth-thresh", type=float, default=0.10)
    p_run.add_argument("--scale-div", type=int, default=1)
    p_run.add_argument("--input-npz", type=Path, default=None)

    p_bench = sub.add_parser("benchmark", help="Run full 3x3 model-dataset ablation benchmark")
    p_bench.add_argument("--jobs", type=int, default=min(os.cpu_count() or 8, 24))
    p_bench.add_argument("--scale-div", type=int, default=1)
    p_bench.add_argument("--sensitivity", action="store_true")

    p_synth = sub.add_parser("synth", help="Run parallel TSMC 28 nm Synopsys DC synthesis & 1 GHz timing closure")
    p_synth.add_argument("--mhz", type=float, default=1000.0)
    p_synth.add_argument("--jobs", type=int, default=8)
    p_synth.add_argument("--cores", type=int, default=4)
    p_synth.add_argument("--no-emit", action="store_true", help="Reuse existing chisel/generated_split/*.sv")

    p_fpga = sub.add_parser("fpga", help="Emit, lint, and build complete FPGA SoC (VCU118 150 MHz or VHK158 100 MHz)")
    p_fpga.add_argument("--board", default="vcu118", choices=("vcu118", "vhk158"), help="Target FPGA board (default: vcu118)")
    p_fpga.add_argument("--vivado", action="store_true", help="Run Vivado 2025.2 full SoC synthesis, P&R & bitstream/PDI")
    p_fpga.add_argument("--mhz", type=int, default=None, help="Target SCARF core clock in MHz (default: 150 VCU118 / 100 VHK158)")
    p_fpga.add_argument("--jobs", type=int, default=16, help="Parallel Vivado jobs (default: 16)")
    p_fpga.add_argument("--mem-target", default="ddr4", choices=("ddr4", "hbm"), help="VHK158 memory target (default: ddr4)")

    p_plot = sub.add_parser("plot", help="Generate all Golden-Ratio figures and architecture diagrams")
    p_plot.add_argument("--no-diagrams", action="store_true")

    args = parser.parse_args()
    if args.cmd == "build":
        cmd_build(fsdr_cache=args.fsdr_cache)
    elif args.cmd == "test":
        cmd_test()
    elif args.cmd == "run":
        rec = run_single_rtl(
            args.model,
            args.dataset,
            args.mode,
            fsdr_cache=args.fsdr_cache,
            fsdr_hamming=args.fsdr_hamming,
            saes_feat_thresh=args.saes_feat_thresh,
            saes_depth_thresh=args.saes_depth_thresh,
            scale_div=args.scale_div,
            input_npz=args.input_npz,
        )
        print(json.dumps(rec, indent=2))
    elif args.cmd == "benchmark":
        cmd_benchmark(jobs=args.jobs, scale_div=args.scale_div, run_sensitivity=args.sensitivity)
    elif args.cmd == "synth":
        cmd_synth(mhz=args.mhz, jobs=args.jobs, cores=args.cores, emit_rtl=not args.no_emit)
    elif args.cmd == "fpga":
        cmd_fpga(run_vivado=args.vivado, board=args.board, mhz=args.mhz, jobs=args.jobs, mem_target=args.mem_target)
    elif args.cmd == "plot":
        cmd_plot(diagrams=not args.no_diagrams)


if __name__ == "__main__":
    main()
