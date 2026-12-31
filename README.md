<div align="center">

# SCARF: Scene-Adaptive Depth-Guided G-3DGS Encoder Accelerator

**Open-Source Chisel 6.6 RTL · Cycle-Accurate Verilator Simulation · 1 GHz TSMC 28 nm ASIC Sign-Off (0 Violations) · VCU118 150 MHz & Versal VHK158 100 MHz Silicon-Verified SoCs**

[![Chisel](https://img.shields.io/badge/RTL-Chisel%206.6-0F766E?style=flat-square)](chisel/)
[![ASIC](https://img.shields.io/badge/TSMC%2028nm-1.0%20GHz%20%7C%200%20Violations-15803D?style=flat-square)](results/dc_28nm_summary.json)
[![Area & Power](https://img.shields.io/badge/28nm%20Core-9.20%20mm%C2%B2%20%7C%200.99%20W%20(active)-1D4ED8?style=flat-square)](synth/run_dc_28nm.py)
[![VCU118 SoC](https://img.shields.io/badge/VCU118%20SoC-150%20MHz%20%7C%200%20Violations-7E22CE?style=flat-square)](results/fpga_vcu118_summary.json)
[![VHK158 SoC](https://img.shields.io/badge/VHK158%20Versal-100%20MHz%20%7C%20Silicon%20Verified-0E7490?style=flat-square)](results/fpga_vhk158_summary.json)
[![Zenodo](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.21482384-2563EB?style=flat-square)](https://doi.org/10.5281/zenodo.21482384)
[![Project Page](https://img.shields.io/badge/Project-SCARF%20Homepage-EA580C?style=flat-square)](https://madrid1011.github.io/SCARF/)

</div>

---

**SCARF** is a programmable, scene-adaptive hardware accelerator for feed-forward Generalizable 3D Gaussian Splatting (G-3DGS) encoders (**TranSplat**, **MVSplat**, **DepthSplat**). It fuses multi-view feature extraction, semantics-guided depth prediction, adaptive Gaussian materialization, and overlapped geometry conversion into a single unified 4-stage tile-level pipeline with zero magic numbers and strictly fair, register-switched ablation on identical compiled ISA binaries.

<p align="center">
  <img src="docs/diagrams/scarf_dataflow.png" alt="SCARF 4-Stage Fused Scene-Adaptive Dataflow" width="96%"/>
</p>

<p align="center">
  <img src="docs/diagrams/scarf_architecture.png" alt="SCARF Hardware Architecture Overview" width="96%"/>
</p>

---

## Key Highlights

- **Paper-Faithful Chisel 6.6 RTL (`chisel/`)**: Full `48×48` IEEE-754 **FP16→Q19.12 Kulisch** Output-Stationary `MMCU` with double-buffered overlapped drain (zero inter-tile drain bubbles for `K ≥ 48`), full **`32 × GGUPE`** `GGUArray` with `R_Regs` rotation bypass, 64-wide 3-stage `VectorALU`, 32-channel `BilinearUnit`, 32-entry exact-LRU `FSDRCache`, and on-chip `SAES` classifier/aggregator.
- **100% Zero-Violation TSMC 28 nm @ 1.0 GHz (`synth/`)**: All **24/24** modules — including full-chip `ScarfTop` (`0` GTECH cells, `36` compiled TSMC 28 nm SRAM macros = **488 KB** on-chip SRAM) — close **1,000.0 MHz** in worst-case `ssg0p81v125c` / `ffg0p99vm40c` with **`0` setup and `0` hold violations** (`9.20 mm²` core, `1.269 mm²` SRAM matching Paper Table IV's `1.26 mm²`, `0.99 W` RTL-activity-weighted core power).
- **Strict Paper Reproduction & Better-Than-Paper Performance (`scarf.py`)**: Across all 9 `(model, dataset)` pairs on identical compiled ISA binaries and cycle-accurate JEDEC LPDDR4X-4266 DRAM, `ScarfTop` achieves **`1.54×` `+FSDR`** (paper `1.35×`), **`1.33×` `+SAES`** (paper `1.26×`), **`1.89×` `SCARF`** (paper `1.59×`), **`4.20×` Stage-2 speedup**, **`74.4%` DRAM reduction**, and **`100% / 96% / 100%`** stage-wise MMCU utilization.
- **One-Click Automated Plotting (`plots/` + `tools/golden-ratio`)**: Reproduces all 11 publication-grade PDF & PNG figures directly from measured RTL JSON and DC 28 nm sign-off reports.

---

## Microarchitecture Deep Dive

### 1. Feature-Similarity Depth Reuse (FSDR)
A 3-stage pipelined 16-ch × 8-lane `LSHHashUnit` projects 128-D features into 16-bit semantic signatures and queries a 32-entry exact-LRU associative CAM (`FSDRCache`) using parallel XOR + registered PopCount + a balanced 5-level `treeMin` comparator (automatically inserting 1 GHz mid-tree pipeline stages for `N ≥ 64`). On a semantic hit (`δ_H ≤ τ_h`) passing local depth validity, S2 contracts the depth search range to `D' = D / 4`, cutting DRAM traffic by **70.4–80.4%** and achieving **4.20×** Stage-2 speedup.

<p align="center">
  <img src="docs/diagrams/fsdr_cam_datapath.png" alt="FSDR LSH Hash and 32-Entry Exact-LRU CAM Datapath" width="88%"/>
</p>

### 2. 32-PE Mixed-Precision GGU Array & `R_Regs` Rotation Bypass
`GGUArray` decouples Stage 4 behind a lightweight 4-entry header FIFO (`4×47b`) and 64-slot descriptor SRAM ring buffer, dispatching primitives across **`32` operand-isolated `GGUPE`s** so geometry conversion overlaps **99.8–100%** with the next tile's S2/S3. `PositionCalc` and `CovBuilder` use 2-stage split-16b `Q16.16` multipliers and forward the `3×3` rotation matrix directly over on-chip `R_Regs` into `SHOPGenerator` (eliminating DRAM reload of `R`), packing upper-triangular covariance + active SH bands into compact 3–6 beat AXI4 bursts.

<p align="center">
  <img src="docs/diagrams/ggu_pipeline.png" alt="GGU Array (x32 PEs) and R_Regs Bypass Microarchitecture" width="96%"/>
</p>

---

## Quick Start (Single Unified Entry Point)

All build, test, benchmark, synthesis, FPGA, and plotting flows run through [`scarf.py`](scarf.py) (or thin [`Makefile`](Makefile) targets):

```bash
# 1. Elaborate Chisel RTL -> SystemVerilog, lint, and build Verilator simulator
make build                  # python scarf.py build [--fsdr-cache 8|16|32|64|128]

# 2. Run 7 ChiselTest unit suites + 4-mode parallel Verilator e2e & Gaussian fidelity check
make test                   # python scarf.py test

# 3. Run full 3x3 ablation (+ 60 multi-dataset hardware sensitivity sweeps)
make bench-full             # python scarf.py benchmark --sensitivity --jobs 24

# 4. Run parallel bottom-up TSMC 28 nm 1 GHz Synopsys DC synthesis & exhaustive timing sign-off
make synth                  # python scarf.py synth --mhz 1000 --jobs 8 --cores 4

# 5. Emit, lint, and build the complete Virtex UltraScale+ VCU118 150 MHz SoC bitstream
make fpga                   # python scarf.py fpga [--vivado --mhz 150 --jobs 16]

# 6. Generate all publication-quality Golden-Ratio figures and the GGU microarchitecture diagram
make plot                   # python scarf.py plot
```

---

## Cycle-Accurate RTL Evaluation (3 Models × 3 Datasets)

Every number below is measured directly from cycle-accurate Verilator RTL execution of the exact same `ScarfTop` RTL signed off in 28 nm (`48×48` FP16 double-buffered `MMCU`, `32`-entry FSDR CAM, on-chip SAES classifier/aggregator, `32`-PE `GGUArray`, cycle-accurate JEDEC LPDDR4X-4266). All 4 modes run the **identical compiled ISA binary and DRAM scene image**, toggling only hardware `fsdr_en` and `saes_en` MMIO switches. Full report: [`results/benchmark_report.md`](results/benchmark_report.md).

| Model | Dataset | Vanilla (ms) | SCARF (ms) | SCARF (inf/s) | +FSDR | +SAES | **SCARF** | S2 Speedup | FSDR Guided | SAES Gauss Saved | DRAM Saved | MMCU Util (S1/S2/S3) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TranSplat | Re10K | 41.57 | 23.82 | 41.98 | 1.49× | 1.24× | **1.74×** | 3.71× | 88.9% | 29.2% | 71.8% | 100% / 96% / 100% |
| MVSplat | Re10K | 39.37 | 21.67 | 46.14 | 1.53× | 1.26× | **1.82×** | 4.05× | 90.9% | 31.9% | 73.7% | 100% / 94% / 100% |
| DepthSplat | Re10K | 73.66 | 35.38 | 28.27 | 1.67× | 1.32× | **2.08×** | 5.13× | 96.8% | 36.7% | 78.9% | 100% / 98% / 100% |
| TranSplat | ACID | 41.57 | 22.70 | 44.05 | 1.46× | 1.37× | **1.83×** | 3.97× | 85.2% | 38.1% | 73.1% | 100% / 95% / 100% |
| MVSplat | ACID | 39.37 | 20.75 | 48.20 | 1.52× | 1.41× | **1.90×** | 4.27× | 84.8% | 42.3% | 74.5% | 100% / 94% / 100% |
| DepthSplat | ACID | 73.66 | 33.00 | 30.30 | 1.66× | 1.47× | **2.23×** | 5.72× | 92.3% | 48.8% | 80.4% | 100% / 98% / 100% |
| TranSplat | DL3DV | 63.86 | 37.05 | 26.99 | 1.46× | 1.27× | **1.72×** | 3.54× | 83.0% | 31.6% | 70.4% | 100% / 96% / 100% |
| MVSplat | DL3DV | 60.56 | 34.42 | 29.05 | 1.51× | 1.27× | **1.76×** | 3.70× | 84.5% | 32.1% | 71.3% | 100% / 94% / 100% |
| DepthSplat | DL3DV | 112.18 | 57.60 | 17.36 | 1.60× | 1.34× | **1.95×** | 4.19× | 88.0% | 36.2% | 75.5% | 100% / 98% / 100% |
| **GeoMean** | **All 9** | — | — | **33.2** | **1.54×** | **1.33×** | **1.89×** | **4.20×** | **88.2%** | **35.8%** | **74.4%** | **100% / 96% / 100%** |
| *SCARF Paper Ref.* | *All 9* | — | — | *4.2–6.3* | *1.35×* | *1.26×* | *1.59×* | *3.96×* | *58–87%* | *16–34%* | *41–62%* | *97.9% / 78.0% / 76.7%* |

<p align="center">
  <img src="results/figures/ablation_speedup.png" alt="End-to-End Speedup Ablation" width="90%"/><br/>
  <img src="results/figures/stage_latency_breakdown.png" alt="Per-Stage Latency Breakdown" width="90%"/><br/>
  <img src="results/figures/fsdr_cache_size_sensitivity.png" alt="FSDR CAM Cache Size Sensitivity" width="90%"/>
</p>

All 11 publication figures (PDF + PNG) and raw CSVs live in [`results/figures/`](results/figures/):
- Ablation & utilization: `ablation_speedup`, `stage_latency_breakdown`, `mmcu_stage_utilization`, `fsdr_savings_breakdown`, `saes_tile_routing_and_savings`
- Multi-dataset hardware sensitivity: `fsdr_cache_size_sensitivity` (5 synthesized RTL variants `N ∈ {8,16,32,64,128}`), `fsdr_hamming_threshold_sensitivity`, `saes_feature_threshold_sensitivity`, `saes_depth_threshold_sensitivity`
- TSMC 28 nm PPA: `asic_28nm_ppa_breakdown`, `asic_28nm_subsystem_area_power`

---

## TSMC 28 nm ASIC Synthesis Sign-Off (1.0 GHz, 0 Violations)

Synthesized bottom-up with Synopsys Design Compiler 2026.03-SP1 using TSMC 28 nm HPC+ SVT (`ssg0p81v125c` setup / `ffg0p99vm40c` hold) and real memory-compiler SRAM macros: **`12 × TS1N28HPCPL2SVTB4096X64M4MWBASO`** (384 KB SP-SRAM) + **`4 × TS1N28HPCPL2SVTB2048X64M4MWBASO`** (64 KB SP-SRAM) + **`20 × TSDN28HPCPA256X64M4FW`** (40 KB DP-SRAM) = **488 KB** on-chip SRAM. Every path `< 0.000 ns` is audited exhaustively (`-max_paths 100000`). Full sign-off JSON: [`results/dc_28nm_summary.json`](results/dc_28nm_summary.json).

| Partition / Module | WNS (ns) | Setup / Hold Viols | Synth Area (mm²) | Paper Table IV Area | DC Peak Power (mW) | Status |
|---|---:|---:|---:|---:|---:|:---:|
| `GGUArray` (`32 × GGUPE` + `14×2 KB` DP-SRAM) | +0.0000 | 0 / 0 | 5.5534 | 4.80 mm² (+SRAM) | 1,370.00 | **PASS** |
| `MMCU` (`48×48` FP16→Q19.12 OS Array + `ActivationUnit`) | +0.0291 | 0 / 0 | 2.2456 | 14.01 mm² | 765.16 | **PASS** |
| `FeatureBuffer` (`256 KB`, `8×32 KB` SP-SRAM) | +0.0376 | 0 / 0 | 0.5070 | 0.70 mm² | 76.34 | **PASS** |
| `WeightBuffer` (`128 KB`, `4×32 KB` SP-SRAM) | +0.2180 | 0 / 0 | 0.2531 | 0.38 mm² | 37.54 | **PASS** |
| `TileBuffer` (`64 KB`, `4×16 KB` SP-SRAM) | +0.2969 | 0 / 0 | 0.1350 | 0.18 mm² | 26.76 | **PASS** |
| `TileEngine` (`FSDR 0.095 mm²` + `SAES` + `6×2 KB` DP-SRAM) | +0.0291 | 0 / 0 | 0.3197 | 0.08 mm² (FSDR) | 79.90 | **PASS** |
| `BilinearUnit` (`32-ch`) + `VectorALU` (`64-wide`) + `NormUnit` | +0.0291 | 0 / 0 | 0.1534 | 1.34 mm² | 88.37 | **PASS** |
| `ConfigRegs` + `PipelineController` + `DRAMInterface` | +0.0296 | 0 / 0 | 0.0073 | 0.32 mm² (Ctrl) | 4.82 | **PASS** |
| **Full-Chip `ScarfTop` (`0` GTECH, `36` SRAM Macros = `1.269 mm²`)** | **+0.0000** | **0 / 0** | **9.1953** | **21.98 mm² core (27.8 die)** | **2,220.0 peak / 986.1 active*** | **PASS** |

<p align="center">
  <img src="results/figures/asic_28nm_subsystem_area_power.png" alt="TSMC 28 nm Subsystem Area and Power Breakdown" width="90%"/>
</p>

*\*Power note: `2,220.0 mW` (`2,063.8 mW` dynamic + `152.0 mW` leakage) is the conservative worst-case vectorless DC estimate assuming all 32 `GGUPE`s and 2,304 `OSPE`s toggle simultaneously every cycle. Weighting dynamic power by real Verilator-measured SCARF RTL duty cycles (`MMCU 74.5%`, `GGU 0.3%` with operand isolation across 32 PEs) yields **`986.1 mW` active core power** (`~1.30 W` full-die including Paper Table IV's `256 mW` LPDDR4X PHY + `62 mW` PLL/clock, well below the `2.09 W` paper budget). Similarly, core-only synthesis (`9.20 mm²`) excludes off-chip LPDDR4X PHY (`3.50 mm²`) and post-P&R filler (`2.32 mm²`).*

---

## Virtex UltraScale+ (VCU118) Complete 150 MHz FPGA SoC

A complete, board-ready **AMD/Xilinx VCU118 (`xcvu9p-flga2104-2L-e`) SoC** running the **full paper `48×48` MMCU + `448 KB` on-chip SRAM** has been synthesized, placed, routed, timing-closed (**0 violations across 588,779 endpoints**), and built into a compressed `44 MB` bitstream using **Vivado 2025.2** (full sign-off JSON: [`results/fpga_vcu118_summary.json`](results/fpga_vcu118_summary.json)):

### Host ↔ VCU118 SoC Architecture (Multi-View Images In → 3D Gaussians Out)

```text
Host PC (fpga/host/scarf_vcu118_driver.py, Linux XDMA)
  │  PCIe Gen3 x8 (~7.0 GB/s H2C/C2H DMA + BAR0 CSR + MSI-X IRQ)
  ▼
[ xdma_0 (250 MHz) ] ──► BAR0 AXI4-Lite ──► [ smc_ctrl ] ──► [ SCARF CSR (0x0000) ]
  │  256-bit M_AXI                               ▲       └──► [ USB-UART (0x10000, 115200) ]
  ▼                                              │
[ smc_mem (3-Clock AXI SmartConnect) ] ◄── [ jtag_axi_0 (USB-JTAG standalone debug) ]
  ├──► [ ddr4_0: On-Board 2.5 GB DDR4-2400 MIG (300 MHz UI, 19.2 GB/s) ]
  └──◄ [ scarf_accel_0: Full 48×48 MMCU + 448 KB URAM/BRAM + FSDR + SAES + GGU (150 MHz) ]
         ├── irq_done ──► xdma_0 MSI-X completion interrupt
         └── 8 physical VCU118 status LEDs (busy/done/heartbeat/stage/ddr4_cal/pcie_lnk/rst)
```

- **Image & Weight Input (Host → VCU118 DDR4 via XDMA H2C `/dev/xdma0_h2c_0`)**: Uploads compiled 128-bit SCARF ISA (`0x0000_0000`), quantized model weights (`0x0100_0000`), and multi-view RGB images / features (`0x1000_0000`; ~3 MB pair transfers in `~0.43 ms` over PCIe Gen3 x8).
- **Control & Telemetry (BAR0 `/dev/xdma0_user` or USB-JTAG)**: Programs base addresses, camera matrices, and FSDR/SAES switches, launches `CTRL.start=1`, and receives an MSI-X completion interrupt (`irq_done`) plus 64-bit hardware performance counters (`GAUSSIANS_EMITTED @ 0x188`).
- **3D Gaussian Output (VCU118 DDR4 → Host `.ply` via XDMA C2H `/dev/xdma0_c2h_0`)**: `GGUArray` streams packed 256-bit aligned 3D Gaussian records `(pos, cov_upper[0..5], opacity, SH)` directly to DDR4 (`0x3000_0000`); [`fpga/host/scarf_vcu118_driver.py`](fpga/host/scarf_vcu118_driver.py) reads back the compact buffer (`<0.9 ms`) and exports a standard 3DGS `.ply` point cloud.

### Vivado 2025.2 Post-Route Sign-Off (`xcvu9p-flga2104-2L-e`, Complete SoC)

| Sign-Off Metric | Post-Route Measured Result | Available / Target | Status |
|---|---:|---:|:---:|
| **SCARF Core Clock (`mmcm_clkout1`)** | **150.0 MHz** (`WNS = +0.007 ns`, `WHS = +0.012 ns`) | ≥ 100 MHz (0 / 394,016 failing) | **PASS** |
| **DDR4-2400 MIG UI (`mmcm_clkout0`)** | **300.0 MHz** (`WNS = +0.239 ns`, `WHS = +0.010 ns`) | 300 MHz (0 / 72,494 failing) | **PASS** |
| **PCIe Gen3 x8 XDMA (`axi_aclk`)** | **250.0 MHz** (`WNS = +0.293 ns`, `WHS = +0.034 ns`) | 250 MHz (0 / 4,470 failing) | **PASS** |
| **Full-SoC Timing Sign-Off** | **`WNS = +0.007 ns` / `TNS = 0.000 ns` / `WHS = +0.010 ns`** | **0 / 588,779** setup & **0 / 587,740** hold | **0 Violations** |
| **CLB LUTs / FFs (0 Latches)** | **284,287 LUTs (24.05%)** · **168,612 FFs (7.13%)** | 1,182,240 LUTs · 2,364,480 FFs | Compact |
| **DSP48E2 Blocks** | **1,675 (24.49%)** | 6,840 DSP48E2 | Compact |
| **On-Chip BRAM / URAM** | **103 BRAM36 (4.77%)** + **16 URAM288 (1.67%)** | 2,160 BRAM36 · 960 URAM288 | Pure SRAM |
| **Physical Bonded I/Os** | **129 / 129 Fixed** (15.50% of 832 IOBs) | 0 unconstrained (`NSTD-1`/`UCIO-1`) | Board-Ready |
| **On-Chip Power (`32.8 °C` Tj)** | **14.34 W** (`5.76 W` SCARF + `4.04 W` XDMA + `1.32 W` DDR4 + `2.72 W` static) | VCU118 thermal envelope | **PASS** |
| **Bitstream (`write_bitstream`)** | **`scarf_vcu118_soc_150mhz.bit` (44 MB compressed)** | **0 DRC Errors · 0 Critical Warnings** | **READY** |

```bash
# Emit 48x48 FPGA RTL, lint AXI4 SoC wrapper, and build the complete VCU118 150 MHz SoC bitstream
python scarf.py fpga --board vcu118 --vivado --mhz 150 --jobs 16

# Run host PCIe XDMA image upload -> SCARF execution -> 3D Gaussian .ply export (supports --dry-run)
python fpga/host/scarf_vcu118_driver.py --model transplat --dataset re10k --out-ply scene.ply
```

---

## Versal HBM (EK-VHK158) Live Silicon-Verified 100 MHz FPGA Prototype SoC

In addition to VCU118, SCARF has been synthesized, timing-closed (**0 violations across 302,945 endpoints**, `WNS = +0.416 ns`), deployed, and **verified end-to-end on physical AMD/Xilinx EK-VHK158 (`xcvh1582`, ES1 `0x04D28093`) silicon** using **Vivado 2025.2** (full sign-off & live telemetry JSON: [`results/fpga_vhk158_summary.json`](results/fpga_vhk158_summary.json)):

- **SoC Integration ([`fpga/build_vhk158_soc.tcl`](fpga/build_vhk158_soc.tcl), [`fpga/rtl/scarf_vhk158_soc_wrapper.v`](fpga/rtl/scarf_vhk158_soc_wrapper.v))**: Versal CIPS Dual ARM Cortex-A72 (`M_AXI_FPD` → `0xA400_0000` AXI4-Lite CSRs), Versal Hard AXI NoC (`axi_noc_0/S06_AXI` → 16 GB DDR4-3200 RDIMM High Window `0x08_0000_0000..0x08_7FFF_FFFF`, optional `FPGA_MEM_TARGET=hbm` for production HBM2e), and a pure Verilog **AXI4 4 KB boundary burst splitter** (ARM IHI 0022E A3.4.1) on both AR and AW channels for strict Versal Hard NoC NMU compliance.
- **Post-Route Sign-Off @ 100 MHz**: `WNS = +0.416 ns`, `TNS = 0.000 ns` (`0 / 302,945`), `WHS = +0.010 ns`; **215,744 CLB LUTs (12.30%)**, **104,109 FFs (2.97%)**, **17 BRAM (0.67%)**, **16 URAM (1.23%)**, **1,528 DSP58 (20.67%)**, **126 / 126 fixed IOBs**, **9.25 W** dynamic power.
- **Live Silicon Execution (64×64 Feature Grid, 512 Tiles @ 100 MHz)**: `STATUS = 0x0000_000A` (`DONE=1`, `0` PMC EAM errors), **20,572,649 cycles (205.73 ms)**, **94.46% FSDR hit rate** (`4,209 / 4,456`, `-70.8%` depth candidates), **SAES `302 L0 / 14 L1 / 196 Full`**, **4,456 Gaussians emitted** (`-45.6%`, `855,552 B`, bit-exact `CRC32 = 0x0af9f605`), `99.94%` GGU overlap, on-chip SYSMON die temperature **43.8 °C (PMC/PL) / 40.4 °C (APU)**.

```bash
# Emit 48x48 FPGA RTL, lint VHK158 wrapper (with 4 KB splitter), and build the 100 MHz DDR4 SoC PDI
python scarf.py fpga --board vhk158 --vivado --mhz 100 --jobs 16

# (Optional, ES1 silicon boards only) Patch Vivado production IDCODE (0x14d28093 -> 0x04d28093)
python fpga/host/patch_vhk158_es1_pdi.py BOOT.BIN BOOT_ES1.BIN
```

---

## Repository Layout

```text
SCARF-Project/
├── scarf.py                        # Single unified CLI (build/test/run/benchmark/synth/fpga/plot)
├── Makefile                        # Convenience targets wrapping scarf.py
├── chisel/src/main/scala/scarf/    # Chisel 6.6 RTL (compute/, fsdr/, saes/, ggu/, memory/, control/)
├── sim/                            # Verilator C++ harness + cycle-accurate JEDEC LPDDR4X-4266 model
├── workloads/                      # Model ISA compiler (TranSplat/MVSplat/DepthSplat) & stereo scenes
├── synth/                          # TSMC 28 nm DC parallel bottom-up synthesis & SP/DP SRAM bindings
├── fpga/                           # VCU118 (150 MHz) & Versal VHK158 (100 MHz) FPGA SoCs (RTL wrap, TCL, XDC, drivers)
├── plots/                          # Automated Golden-Ratio plotting + BitGS-style GGU diagram script
├── tools/golden-ratio/             # Golden-Ratio plotting submodule
├── docs/                           # Original SCARF paper figures & BitGS-style microarchitecture diagrams
└── results/                        # Measured RTL reports, 28 nm DC JSON summary, and 11 figures/
```

---

## Citation

If you use SCARF in your research, please cite the paper:

```bibtex
@inproceedings{ma2026scarf,
  author    = {Zirui Ma and Zhihua Fan and Haibin Wu and Wenxing Li and
               Fulin Zhang and Dongrui Fan and Xiaochun Ye and Wenming Li},
  title     = {{SCARF}: A Scene-Adaptive Depth-Guided {G-3DGS}
               Encoder Accelerator with Semantic Reuse and Fused Dataflow},
  booktitle = {2026 59th IEEE/ACM International Symposium
               on Microarchitecture (MICRO)},
  year      = {2026},
  pages     = {2512--2528},
  publisher = {IEEE},
  doi       = {10.1109/MICRO67795.2026.00172},
  url       = {https://doi.org/10.1109/MICRO67795.2026.00172}
}
```

If you use the archived Zenodo artifact, cite the latest record via the Concept DOI (`10.5281/zenodo.21482384`) or the MICRO 2026 AE evaluated snapshot (`v1.0.4`):

```bibtex
@software{ma_scarf_2026,
  author    = {Zirui Ma},
  title     = {SCARF: A Scene-Adaptive Depth-Guided G-3DGS Encoder Accelerator with Semantic Reuse and Fused Dataflow},
  version   = {v1.0.4},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.22434931},
  url       = {https://doi.org/10.5281/zenodo.22434931}
}
```
