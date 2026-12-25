#!/usr/bin/env python3
"""One-click publication-quality plotting pipeline for SCARF using Golden-Ratio.

Reads measured RTL simulation data (`results/benchmark_results.json`) and
TSMC 28 nm Synopsys DC sign-off data (`results/dc_28nm_summary.json`),
writes clean CSV tables under `results/figures/csv/`, and invokes
`tools/golden-ratio/main.py` in its native modes (`ablation`, `decomp`, `sensitivity`).

All figures use descriptive semantic names (no paper figure numbering).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parent.parent
GOLDEN_RATIO = ROOT / "tools" / "golden-ratio" / "main.py"
RESULTS_DIR = ROOT / "results"
DEFAULT_BENCH_JSON = RESULTS_DIR / "benchmark_results.json"
DEFAULT_DC_JSON = RESULTS_DIR / "dc_28nm_summary.json"
DEFAULT_FIG_DIR = RESULTS_DIR / "figures"

MODELS = ("transplat", "mvsplat", "depthsplat")
MODEL_DISPLAY = {
    "transplat": "TranSplat",
    "mvsplat": "MVSplat",
    "depthsplat": "DepthSplat",
}
MODEL_SHORT = {
    "transplat": "Tran",
    "mvsplat": "MVS",
    "depthsplat": "Depth",
}
DATASETS = ("re10k", "acid", "dl3dv")
DATASET_DISPLAY = {
    "re10k": "Re10K",
    "acid": "ACID",
    "dl3dv": "DL3DV",
}


def _geomean(vals: Sequence[float]) -> float:
    pos = [v for v in vals if v > 0]
    return math.exp(sum(math.log(v) for v in pos) / len(pos)) if pos else 0.0


def _write_csv(path: Path, header: Sequence[str], rows: Sequence[Sequence[Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    return path


def _run_gr(args: List[str]) -> None:
    cmd = [sys.executable, str(GOLDEN_RATIO), *args]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"Golden-Ratio failed ({res.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )


def plot_ablation_speedup(records: Dict[str, Any], csv_dir: Path, fig_dir: Path) -> None:
    """End-to-end ASIC speedup across 3 models x 3 datasets (+ GeoMean)."""
    rows: List[List[Any]] = []
    agg = {"Vanilla": [], "+FSDR": [], "+SAES": [], "SCARF": []}
    for ds in DATASETS:
        for mdl in MODELS:
            v = records[f"{mdl}/{ds}/vanilla"]["metrics"]["total_cycles"]
            f = records[f"{mdl}/{ds}/fsdr"]["metrics"]["total_cycles"]
            s = records[f"{mdl}/{ds}/saes"]["metrics"]["total_cycles"]
            c = records[f"{mdl}/{ds}/scarf"]["metrics"]["total_cycles"]
            vals = {
                "Vanilla": 1.0,
                "+FSDR": v / f,
                "+SAES": v / s,
                "SCARF": v / c,
            }
            grp = f"{DATASET_DISPLAY[ds]}-{MODEL_SHORT[mdl]}"
            for lbl, val in vals.items():
                agg[lbl].append(val)
                rows.append([grp, lbl, DATASET_DISPLAY[ds], MODEL_SHORT[mdl], round(val, 3)])

    for lbl in ("Vanilla", "+FSDR", "+SAES", "SCARF"):
        rows.append(["Avg-GeoMean", lbl, "GeoMean", "All 9", round(_geomean(agg[lbl]), 3)])

    cpath = _write_csv(
        csv_dir / "ablation_speedup.csv",
        ["group", "label", "major_group", "minor_group", "Normalized Speedup (x)"],
        rows,
    )
    _run_gr([
        "--mode", "ablation",
        "--input", str(cpath),
        "--two_level_xaxis",
        "--width_pt", "540",
        "--palette", "#94A3B8", "#EA580C", "#2563EB", "#0F766E",
        "--output", str(fig_dir / "ablation_speedup"),
    ])
    print("[plot] ablation_speedup.{pdf,png}")


def plot_stage_latency_breakdown(records: Dict[str, Any], csv_dir: Path, fig_dir: Path) -> None:
    """Stacked S1/S2/S3/S4 latency comparison (Vanilla vs SCARF) in ms @ 1 GHz."""
    rows: List[List[Any]] = []
    for ds in DATASETS:
        for mdl in MODELS:
            grp = f"{DATASET_DISPLAY[ds]}-{MODEL_SHORT[mdl]}"
            for mode_key, bar_lbl in (("vanilla", "Vanilla"), ("scarf", "SCARF")):
                m = records[f"{mdl}/{ds}/{mode_key}"]["metrics"]
                # Cycles -> ms at 1 GHz (1e6 cycles = 1 ms)
                for seg, cyc in (
                    ("S1: Feature Ext.", m["s1_cycles"]),
                    ("S2: Depth Pred.", m["s2_cycles"]),
                    ("S3: Materialize", m["s3_cycles"]),
                    ("S4: GGU Tail", m["s4_tail_cycles"]),
                ):
                    rows.append([grp, bar_lbl, seg, DATASET_DISPLAY[ds], MODEL_SHORT[mdl], round(cyc / 1e6, 3)])

    cpath = _write_csv(
        csv_dir / "stage_latency_breakdown.csv",
        ["group", "bar", "segment", "major_group", "minor_group", "Latency at 1 GHz (ms)"],
        rows,
    )
    _run_gr([
        "--mode", "decomp",
        "--input", str(cpath),
        "--two_level_xaxis",
        "--width_pt", "540",
        "--output", str(fig_dir / "stage_latency_breakdown"),
    ])
    print("[plot] stage_latency_breakdown.{pdf,png}")


def plot_mmcu_stage_utilization(records: Dict[str, Any], csv_dir: Path, fig_dir: Path) -> None:
    """Shared 48x48 MMCU systolic utilization across S1, S2, S3."""
    rows: List[List[Any]] = []
    for ds in DATASETS:
        for mdl in MODELS:
            m = records[f"{mdl}/{ds}/scarf"]["metrics"]
            grp = f"{DATASET_DISPLAY[ds]}-{MODEL_SHORT[mdl]}"
            rows.append([grp, "Stage 1 (Conv/ViT)", DATASET_DISPLAY[ds], MODEL_SHORT[mdl], round(m["mmcu_util_s1"] * 100, 1)])
            rows.append([grp, "Stage 2 (Cost Vol.)", DATASET_DISPLAY[ds], MODEL_SHORT[mdl], round(m["mmcu_util_s2"] * 100, 1)])
            rows.append([grp, "Stage 3 (Head/Adapt)", DATASET_DISPLAY[ds], MODEL_SHORT[mdl], round(m["mmcu_util_s3"] * 100, 1)])

    cpath = _write_csv(
        csv_dir / "mmcu_stage_utilization.csv",
        ["group", "label", "major_group", "minor_group", "MMCU Utilization (%)"],
        rows,
    )
    _run_gr([
        "--mode", "ablation",
        "--input", str(cpath),
        "--two_level_xaxis",
        "--width_pt", "540",
        "--palette", "#15803D", "#EA580C", "#2563EB",
        "--output", str(fig_dir / "mmcu_stage_utilization"),
    ])
    print("[plot] mmcu_stage_utilization.{pdf,png}")


def plot_fsdr_savings_breakdown(records: Dict[str, Any], csv_dir: Path, fig_dir: Path) -> None:
    """FSDR guided hit rate, depth candidates eliminated, and total DRAM reduction (%)."""
    rows: List[List[Any]] = []
    for ds in DATASETS:
        for mdl in MODELS:
            v = records[f"{mdl}/{ds}/vanilla"]["metrics"]
            c = records[f"{mdl}/{ds}/scarf"]["metrics"]
            dram_red = (1.0 - c["dram_total_mb"] / max(1e-9, v["dram_total_mb"])) * 100.0
            grp = f"{DATASET_DISPLAY[ds]}-{MODEL_SHORT[mdl]}"
            rows.append([grp, "FSDR Guided Rate", DATASET_DISPLAY[ds], MODEL_SHORT[mdl], round(c["fsdr_guided_rate"] * 100, 1)])
            rows.append([grp, "Depth Cands Saved", DATASET_DISPLAY[ds], MODEL_SHORT[mdl], round(c["fsdr_cands_saved_ratio"] * 100, 1)])
            rows.append([grp, "DRAM Traffic Saved", DATASET_DISPLAY[ds], MODEL_SHORT[mdl], round(dram_red, 1)])

    cpath = _write_csv(
        csv_dir / "fsdr_savings_breakdown.csv",
        ["group", "label", "major_group", "minor_group", "Reduction / Hit Rate (%)"],
        rows,
    )
    _run_gr([
        "--mode", "ablation",
        "--input", str(cpath),
        "--two_level_xaxis",
        "--width_pt", "540",
        "--palette", "#EA580C", "#0F766E", "#1D4ED8",
        "--output", str(fig_dir / "fsdr_savings_breakdown"),
    ])
    print("[plot] fsdr_savings_breakdown.{pdf,png}")


def plot_saes_tile_routing(records: Dict[str, Any], csv_dir: Path, fig_dir: Path) -> None:
    """SAES adaptive tile routing distribution (L0 / L1 / Full) + Gaussians saved."""
    rows: List[List[Any]] = []
    for ds in DATASETS:
        for mdl in MODELS:
            c = records[f"{mdl}/{ds}/scarf"]["metrics"]
            grp = f"{DATASET_DISPLAY[ds]}-{MODEL_SHORT[mdl]}"
            rows.append([grp, "Tile Path Mix", "Level 0 (Repr.)", DATASET_DISPLAY[ds], MODEL_SHORT[mdl], round(c["saes_l0_rate"] * 100, 1)])
            rows.append([grp, "Tile Path Mix", "Level 1 (Depth-Wt)", DATASET_DISPLAY[ds], MODEL_SHORT[mdl], round(c["saes_l1_rate"] * 100, 1)])
            rows.append([grp, "Tile Path Mix", "Full Per-Pixel", DATASET_DISPLAY[ds], MODEL_SHORT[mdl], round(c["saes_full_rate"] * 100, 1)])
            rows.append([grp, "Gaussians Saved", "", DATASET_DISPLAY[ds], MODEL_SHORT[mdl], round(c["gaussians_saved_ratio"] * 100, 1)])

    cpath = _write_csv(
        csv_dir / "saes_tile_routing_and_savings.csv",
        ["group", "bar", "segment", "major_group", "minor_group", "Share / Reduction (%)"],
        rows,
    )
    _run_gr([
        "--mode", "decomp",
        "--input", str(cpath),
        "--two_level_xaxis",
        "--width_pt", "540",
        "--output", str(fig_dir / "saes_tile_routing_and_savings"),
    ])
    print("[plot] saes_tile_routing_and_savings.{pdf,png}")


def _write_sensitivity_panel(
    path: Path,
    xlabel: str,
    caption: str,
    left_label: str,
    right_label: str,
    rows: List[List[Any]],
) -> Path:
    all_rows: List[List[Any]] = [
        ["__xlabel__", xlabel, "", ""],
        ["__caption__", "", caption, ""],
        ["__ymode__", "", "variation", "variation"],
        *rows,
    ]
    return _write_csv(path, ["group", "x", left_label, right_label], all_rows)


def plot_sensitivity_sweeps(sensitivity: Optional[Dict[str, Any]], csv_dir: Path, fig_dir: Path) -> None:
    """Generate dual-axis sensitivity plots for FSDR CAM size, tau_h, tau_f, and tau_d."""
    if not sensitivity:
        return

    # 1. FSDR CAM cache size (8..128) — multi-dataset or single-dataset
    if sensitivity.get("fsdr_cache_size"):
        by_ds: Dict[str, List[Dict[str, Any]]] = {}
        for r in sensitivity["fsdr_cache_size"]:
            by_ds.setdefault(r["dataset"], []).append(r)
        panel_csvs: List[str] = []
        for idx, ds in enumerate([d for d in DATASETS if d in by_ds]):
            pts = sorted(by_ds[ds], key=lambda x: x["fsdr_cache_entries"])
            rows = [
                [
                    "",
                    str(p["fsdr_cache_entries"]),
                    round(p["metrics"]["throughput_inf_s"], 2),
                    round(p["metrics"]["fsdr_guided_rate"] * 100.0, 1),
                ]
                for p in pts
            ]
            letter = chr(ord("a") + idx)
            cpath = _write_sensitivity_panel(
                csv_dir / f"sens_fsdr_cache_{ds}.csv",
                "FSDR CAM Entries (N)",
                f"({letter}) {DATASET_DISPLAY[ds]}",
                "Throughput (inf/s)",
                "FSDR Guided (%)",
                rows,
            )
            panel_csvs.append(str(cpath))
        width = "540" if len(panel_csvs) >= 3 else "240"
        _run_gr([
            "--mode", "sensitivity",
            "--inputs", *panel_csvs,
            "--width_pt", width,
            "--output", str(fig_dir / "fsdr_cache_size_sensitivity"),
        ])
        print("[plot] fsdr_cache_size_sensitivity.{pdf,png}")

    # 2. FSDR Hamming threshold (tau_h = 1..5)
    if sensitivity.get("hamming_thresh"):
        by_ds = {}
        for r in sensitivity["hamming_thresh"]:
            by_ds.setdefault(r["dataset"], []).append(r)
        panel_csvs = []
        for idx, ds in enumerate([d for d in DATASETS if d in by_ds]):
            pts = sorted(by_ds[ds], key=lambda x: x["fsdr_hamming_thresh"])
            rows = [
                [
                    "",
                    str(p["fsdr_hamming_thresh"]),
                    round(p["metrics"]["throughput_inf_s"], 2),
                    round(p["metrics"]["dram_total_mb"], 2),
                ]
                for p in pts
            ]
            letter = chr(ord("a") + idx)
            cpath = _write_sensitivity_panel(
                csv_dir / f"sens_fsdr_hamming_{ds}.csv",
                "Hamming Threshold (tau_h)",
                f"({letter}) {DATASET_DISPLAY[ds]}",
                "Throughput (inf/s)",
                "DRAM Traffic (MB)",
                rows,
            )
            panel_csvs.append(str(cpath))
        width = "540" if len(panel_csvs) >= 3 else "240"
        _run_gr([
            "--mode", "sensitivity",
            "--inputs", *panel_csvs,
            "--width_pt", width,
            "--output", str(fig_dir / "fsdr_hamming_threshold_sensitivity"),
        ])
        print("[plot] fsdr_hamming_threshold_sensitivity.{pdf,png}")

    # 3. SAES feature variance threshold (tau_f = 0.10..0.50) — 3 panels (Re10K / ACID / DL3DV)
    if sensitivity.get("saes_feat_thresh"):
        by_ds = {}
        for r in sensitivity["saes_feat_thresh"]:
            by_ds.setdefault(r["dataset"], []).append(r)
        panel_csvs = []
        for idx, ds in enumerate([d for d in DATASETS if d in by_ds]):
            pts = sorted(by_ds[ds], key=lambda x: x["saes_feat_var_thresh"])
            rows = [
                [
                    "",
                    f"{p['saes_feat_var_thresh']:.2f}",
                    round(p["metrics"]["throughput_inf_s"], 2),
                    round(p["metrics"]["gaussians_saved_ratio"] * 100.0, 1),
                ]
                for p in pts
            ]
            letter = chr(ord("a") + idx)
            cpath = _write_sensitivity_panel(
                csv_dir / f"sens_saes_tau_f_{ds}.csv",
                "Feature Variance Threshold (tau_f)",
                f"({letter}) {DATASET_DISPLAY[ds]}",
                "Throughput (inf/s)",
                "Gaussians Saved (%)",
                rows,
            )
            panel_csvs.append(str(cpath))
        width = "540" if len(panel_csvs) >= 3 else "240"
        _run_gr([
            "--mode", "sensitivity",
            "--inputs", *panel_csvs,
            "--width_pt", width,
            "--output", str(fig_dir / "saes_feature_threshold_sensitivity"),
        ])
        print("[plot] saes_feature_threshold_sensitivity.{pdf,png}")

    # 4. SAES depth std threshold (tau_d = 0.01..0.50) — 3 panels (Re10K / ACID / DL3DV)
    if sensitivity.get("saes_depth_thresh"):
        by_ds = {}
        for r in sensitivity["saes_depth_thresh"]:
            by_ds.setdefault(r["dataset"], []).append(r)
        panel_csvs = []
        for idx, ds in enumerate([d for d in DATASETS if d in by_ds]):
            pts = sorted(by_ds[ds], key=lambda x: x["saes_depth_std_thresh"])
            rows = [
                [
                    "",
                    f"{p['saes_depth_std_thresh']:.2f}",
                    round(p["metrics"]["throughput_inf_s"], 2),
                    round(p["metrics"]["gaussians_saved_ratio"] * 100.0, 1),
                ]
                for p in pts
            ]
            letter = chr(ord("a") + idx)
            cpath = _write_sensitivity_panel(
                csv_dir / f"sens_saes_tau_d_{ds}.csv",
                "Depth Std Threshold (tau_d)",
                f"({letter}) {DATASET_DISPLAY[ds]}",
                "Throughput (inf/s)",
                "Gaussians Saved (%)",
                rows,
            )
            panel_csvs.append(str(cpath))
        width = "540" if len(panel_csvs) >= 3 else "240"
        _run_gr([
            "--mode", "sensitivity",
            "--inputs", *panel_csvs,
            "--width_pt", width,
            "--output", str(fig_dir / "saes_depth_threshold_sensitivity"),
        ])
        print("[plot] saes_depth_threshold_sensitivity.{pdf,png}")


def plot_asic_28nm_ppa(dc_path: Path, csv_dir: Path, fig_dir: Path) -> None:
    """TSMC 28 nm 1 GHz Synopsys DC area & power breakdown by subsystem."""
    if not dc_path.is_file():
        print(f"[plot] skipping ASIC PPA chart ({dc_path} not yet generated)")
        return
    dc = json.loads(dc_path.read_text(encoding="utf-8"))
    mods = dc.get("modules", {})
    if not mods:
        return

    def _get(name: str, field: str) -> float:
        return float(mods.get(name, {}).get(field, 0.0))

    # Group real synthesized TSMC 28 nm top-level partitions (non-overlapping, sums to ScarfTop!)
    subsystems = [
        ("MMCU", _get("MMCU", "total_area_mm2"), _get("MMCU", "total_power_mw")),
        (
            "SRAM SPM",
            sum(_get(m, "total_area_mm2") for m in ("WeightBuffer", "FeatureBuffer", "TileBuffer")),
            sum(_get(m, "total_power_mw") for m in ("WeightBuffer", "FeatureBuffer", "TileBuffer")),
        ),
        ("GGU", _get("GGUArray", "total_area_mm2"), _get("GGUArray", "total_power_mw")),
        ("Tile FSDR", _get("TileEngine", "total_area_mm2"), _get("TileEngine", "total_power_mw")),
        (
            "MVU Ctrl",
            sum(_get(m, "total_area_mm2") for m in ("BilinearUnit", "VectorALU", "NormUnit", "PipelineController", "ConfigRegs", "DRAMInterface")),
            sum(_get(m, "total_power_mw") for m in ("BilinearUnit", "VectorALU", "NormUnit", "PipelineController", "ConfigRegs", "DRAMInterface")),
        ),
    ]

    area_tot = max(1e-6, sum(x[1] for x in subsystems))
    pwr_tot = max(1e-6, sum(x[2] for x in subsystems))

    area_rows = [[name, "Area (mm^2)", round(a, 3)] for name, a, _ in subsystems]
    pwr_rows = [[name, "Power (mW)", round(p, 1)] for name, _, p in subsystems]
    share_rows: List[List[Any]] = []
    for name, a, p in subsystems:
        share_rows.append(["Core Area", "TSMC 28nm", name, round(a / area_tot * 100.0, 1)])
        share_rows.append(["Core Power", "TSMC 28nm", name, round(p / pwr_tot * 100.0, 1)])

    c_share = _write_csv(
        csv_dir / "asic_28nm_ppa_share.csv",
        ["group", "bar", "segment", "Share of Synthesized Core (%)"],
        share_rows,
    )
    _run_gr([
        "--mode", "decomp",
        "--input", str(c_share),
        "--width_pt", "540",
        "--output", str(fig_dir / "asic_28nm_ppa_breakdown"),
    ])

    c_abs_a = _write_csv(csv_dir / "asic_28nm_area_mm2.csv", ["group", "label", "Area (mm^2)"], [["__caption__", "", "(a) Subsystem Area (mm^2)"], *area_rows])
    c_abs_p = _write_csv(csv_dir / "asic_28nm_power_mw.csv", ["group", "label", "Power (mW)"], [["__caption__", "", "(b) Subsystem Power (mW)"], *pwr_rows])
    _run_gr([
        "--mode", "ablation",
        "--inputs", str(c_abs_a), str(c_abs_p),
        "--panel_cols", "2",
        "--width_pt", "540",
        "--palette", "#0F766E",
        "--output", str(fig_dir / "asic_28nm_subsystem_area_power"),
    ])
    print("[plot] asic_28nm_ppa_breakdown.{pdf,png} & asic_28nm_subsystem_area_power.{pdf,png}")


def generate_all(bench_json: Path, dc_json: Path, fig_dir: Path) -> None:
    if not bench_json.is_file():
        raise FileNotFoundError(f"Missing benchmark JSON: {bench_json}")
    data = json.loads(bench_json.read_text(encoding="utf-8"))
    records = data["records"]
    sensitivity = data.get("sensitivity")

    csv_dir = fig_dir / "csv"
    csv_dir.mkdir(parents=True, exist_ok=True)

    plot_ablation_speedup(records, csv_dir, fig_dir)
    plot_stage_latency_breakdown(records, csv_dir, fig_dir)
    plot_mmcu_stage_utilization(records, csv_dir, fig_dir)
    plot_fsdr_savings_breakdown(records, csv_dir, fig_dir)
    plot_saes_tile_routing(records, csv_dir, fig_dir)
    plot_sensitivity_sweeps(sensitivity, csv_dir, fig_dir)
    plot_asic_28nm_ppa(dc_json, csv_dir, fig_dir)
    print(f"[plot] All publication figures written to {fig_dir}")


def main() -> None:
    p = argparse.ArgumentParser(description="Generate SCARF publication figures via Golden-Ratio")
    p.add_argument("--bench-json", type=Path, default=DEFAULT_BENCH_JSON)
    p.add_argument("--dc-json", type=Path, default=DEFAULT_DC_JSON)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_FIG_DIR)
    args = p.parse_args()
    generate_all(args.bench_json, args.dc_json, args.out_dir)


if __name__ == "__main__":
    main()
