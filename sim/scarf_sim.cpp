#include "VScarfTop.h"
#include "verilated.h"
#include "lpddr4x_model.hpp"

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

struct MMIOEntry {
  uint32_t addr;
  uint32_t data;
};

// Minimal zero-dependency parser for flat key=hex_or_dec config files emitted by workloads/isa.py
std::vector<MMIOEntry> loadMMIOConfig(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("Cannot open MMIO config: " + path);
  std::vector<MMIOEntry> entries;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream iss(line);
    std::string a_str, d_str;
    if (!(iss >> a_str >> d_str)) continue;
    uint32_t addr = static_cast<uint32_t>(std::stoul(a_str, nullptr, 0));
    uint32_t data = static_cast<uint32_t>(std::stoul(d_str, nullptr, 0));
    entries.push_back({addr, data});
  }
  return entries;
}

void loadBinaryToDRAM(const std::string& path, std::vector<uint8_t>& dram) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) throw std::runtime_error("Cannot open DRAM binary: " + path);
  const auto size = static_cast<size_t>(in.tellg());
  if (size > dram.size()) {
    dram.resize(((size + 4095) / 4096) * 4096, 0);
  }
  in.seekg(0, std::ios::beg);
  in.read(reinterpret_cast<char*>(dram.data()), static_cast<std::streamsize>(size));
}

void tick(VScarfTop* dut, LPDDR4XModel& dram, uint64_t& cycle) {
  // Drive AXI inputs from LPDDR4X model BEFORE rising clock edge
  dut->io_axi_arReady = dram.canAcceptRead() ? 1 : 0;
  dut->io_axi_rValid  = dram.readDataValid(cycle) ? 1 : 0;
  dut->io_axi_rLast   = dram.readDataLast() ? 1 : 0;
  if (dut->io_axi_rValid) {
    uint32_t words[8];
    dram.getReadBeat(words);
    for (int i = 0; i < 8; ++i) dut->io_axi_rData[i] = words[i];
  } else {
    for (int i = 0; i < 8; ++i) dut->io_axi_rData[i] = 0;
  }

  dut->io_axi_awReady = dram.canAcceptWrite() ? 1 : 0;
  dut->io_axi_wReady  = dram.writeDataReady(cycle) ? 1 : 0;
  dut->io_axi_bValid  = dram.writeRespValid(cycle) ? 1 : 0;

  dut->clock = 0;
  dut->eval();

  // Sample AXI handshakes at rising edge
  const bool ar_fire = dut->io_axi_arValid && dut->io_axi_arReady;
  const bool r_fire  = dut->io_axi_rValid  && dut->io_axi_rReady;
  const bool aw_fire = dut->io_axi_awValid && dut->io_axi_awReady;
  const bool w_fire  = dut->io_axi_wValid  && dut->io_axi_wReady;
  const bool b_fire  = dut->io_axi_bValid  && dut->io_axi_bReady;

  const uint32_t ar_addr = dut->io_axi_arAddr;
  const uint8_t  ar_len  = dut->io_axi_arLen;
  const uint32_t aw_addr = dut->io_axi_awAddr;
  const uint8_t  aw_len  = dut->io_axi_awLen;
  const bool     w_last  = dut->io_axi_wLast != 0;
  uint32_t       w_words[8];
  for (int i = 0; i < 8; ++i) w_words[i] = dut->io_axi_wData[i];

  dut->clock = 1;
  dut->eval();

  // Advance DRAM state machine on accepted handshakes
  if (r_fire)  dram.consumeReadBeat();
  if (ar_fire) dram.issueRead(ar_addr, ar_len, cycle);
  if (w_fire)  dram.acceptWriteBeat(w_words, w_last, cycle);
  if (aw_fire) dram.issueWrite(aw_addr, aw_len, cycle);
  if (b_fire)  dram.consumeWriteResp();

  cycle++;
}

void writeMMIO(VScarfTop* dut, LPDDR4XModel& dram, uint64_t& cycle,
               uint32_t addr, uint32_t data) {
  dut->io_cfgWrEn   = 1;
  dut->io_cfgWrAddr = addr & 0xFFF;
  dut->io_cfgWrData = data;
  tick(dut, dram, cycle);
  dut->io_cfgWrEn = 0;
}

uint32_t readMMIO(VScarfTop* dut, uint32_t addr) {
  dut->io_cfgRdAddr = addr & 0xFFF;
  dut->eval();
  return dut->io_cfgRdData;
}

uint64_t readMMIO64(VScarfTop* dut, uint32_t lo_addr, uint32_t hi_addr) {
  uint64_t lo = readMMIO(dut, lo_addr);
  uint64_t hi = readMMIO(dut, hi_addr);
  return lo | (hi << 32);
}

} // namespace

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);

  std::string dram_bin;
  std::string mmio_cfg;
  std::string dump_out;
  uint32_t    dump_addr = 0;
  uint32_t    dump_bytes = 0;
  uint64_t    max_cycles = 500000000ULL;
  size_t      dram_mb = 64;

  for (int i = 1; i < argc; ++i) {
    std::string a(argv[i]);
    if (a == "--dram-bin" && i + 1 < argc)        dram_bin = argv[++i];
    else if (a == "--mmio-cfg" && i + 1 < argc)   mmio_cfg = argv[++i];
    else if (a == "--dump-out" && i + 1 < argc)   dump_out = argv[++i];
    else if (a == "--dump-addr" && i + 1 < argc)  dump_addr = std::stoul(argv[++i], nullptr, 0);
    else if (a == "--dump-bytes" && i + 1 < argc) dump_bytes = std::stoul(argv[++i], nullptr, 0);
    else if (a == "--max-cycles" && i + 1 < argc) max_cycles = std::stoull(argv[++i], nullptr, 0);
    else if (a == "--dram-mb" && i + 1 < argc)    dram_mb = std::stoull(argv[++i], nullptr, 0);
  }

  if (dram_bin.empty() || mmio_cfg.empty()) {
    std::cerr << "Usage: scarf_sim --dram-bin <file> --mmio-cfg <file> [--max-cycles N] "
                 "[--dump-out <file> --dump-addr A --dump-bytes B]\n";
    return 1;
  }

  LPDDR4XModel dram(dram_mb * 1024ULL * 1024ULL);
  loadBinaryToDRAM(dram_bin, dram.memory());
  auto mmio = loadMMIOConfig(mmio_cfg);

  auto* dut = new VScarfTop;
  dut->io_cfgWrEn   = 0;
  dut->io_cfgWrAddr = 0;
  dut->io_cfgWrData = 0;
  dut->io_cfgRdAddr = 0;

  uint64_t cycle = 0;
  dut->reset = 1;
  for (int i = 0; i < 8; ++i) tick(dut, dram, cycle);
  dut->reset = 0;

  // Program MMIO registers (except CTRL=0x000, written last to launch!)
  for (const auto& kv : mmio) {
    if (kv.addr == 0x000) continue;
    writeMMIO(dut, dram, cycle, kv.addr, kv.data);
  }

  const auto wall_start = std::chrono::steady_clock::now();
  const uint64_t start_cycle = cycle;

  // Pulse CTRL.start (bit 0) + flushFSDR (bit 1)
  writeMMIO(dut, dram, cycle, 0x000, 0x3);

  bool finished = false;
  while (cycle - start_cycle < max_cycles) {
    tick(dut, dram, cycle);
    if (dut->io_done) {
      finished = true;
      break;
    }
  }

  const auto wall_end = std::chrono::steady_clock::now();
  const double wall_sec = std::chrono::duration<double>(wall_end - wall_start).count();

  if (!finished) {
    std::cerr << "{\"error\":\"timeout\",\"cycles\":" << (cycle - start_cycle)
              << ",\"stage\":" << static_cast<int>(dut->io_activeStage) << "}\n";
    delete dut;
    return 2;
  }

  // Read back ALL hardware performance counters via MMIO
  const uint64_t total_cycles    = readMMIO64(dut, 0x100, 0x104);
  const uint64_t s1_cycles       = readMMIO64(dut, 0x108, 0x10C);
  const uint64_t s2_cycles       = readMMIO64(dut, 0x110, 0x114);
  const uint64_t s3_cycles       = readMMIO64(dut, 0x118, 0x11C);
  const uint64_t s4_tail_cycles  = readMMIO64(dut, 0x120, 0x124);
  const uint64_t mmcu_s1         = readMMIO64(dut, 0x128, 0x12C);
  const uint64_t mmcu_s2         = readMMIO64(dut, 0x130, 0x134);
  const uint64_t mmcu_s3         = readMMIO64(dut, 0x138, 0x13C);
  const uint32_t ggu_active      = readMMIO(dut, 0x140);
  const uint32_t ggu_overlapped  = readMMIO(dut, 0x144);
  const uint64_t dram_rd_beats   = readMMIO64(dut, 0x148, 0x14C);
  const uint64_t dram_wr_beats   = readMMIO64(dut, 0x150, 0x154);
  const uint32_t dram_stalls     = readMMIO(dut, 0x158);
  const uint32_t fsdr_queries    = readMMIO(dut, 0x15C);
  const uint32_t fsdr_hits       = readMMIO(dut, 0x160);
  const uint32_t fsdr_misses     = readMMIO(dut, 0x164);
  const uint32_t fsdr_rejects    = readMMIO(dut, 0x168);
  const uint32_t fsdr_cands_full = readMMIO(dut, 0x16C);
  const uint32_t fsdr_cands_exec = readMMIO(dut, 0x170);
  const uint32_t saes_tiles      = readMMIO(dut, 0x174);
  const uint32_t saes_l0         = readMMIO(dut, 0x178);
  const uint32_t saes_l1         = readMMIO(dut, 0x17C);
  const uint32_t saes_full       = readMMIO(dut, 0x180);
  const uint32_t gauss_base      = readMMIO(dut, 0x184);
  const uint32_t gauss_emit      = readMMIO(dut, 0x188);
  const uint32_t mmcu_busy_s1    = readMMIO(dut, 0x18C);
  const uint32_t mmcu_busy_s2    = readMMIO(dut, 0x190);
  const uint32_t mmcu_busy_s3    = readMMIO(dut, 0x194);

  if (!dump_out.empty() && dump_bytes > 0 &&
      static_cast<size_t>(dump_addr) + dump_bytes <= dram.memory().size()) {
    std::ofstream out(dump_out, std::ios::binary);
    out.write(reinterpret_cast<const char*>(dram.memory().data() + dump_addr), dump_bytes);
  }

  const auto& ds = dram.stats();
  const double sim_kcps = (wall_sec > 0.0) ? (static_cast<double>(total_cycles) / wall_sec / 1e3) : 0.0;

  std::cout << "{"
            << "\"total_cycles\":" << total_cycles
            << ",\"s1_cycles\":" << s1_cycles
            << ",\"s2_cycles\":" << s2_cycles
            << ",\"s3_cycles\":" << s3_cycles
            << ",\"s4_tail_cycles\":" << s4_tail_cycles
            << ",\"mmcu_active_s1\":" << mmcu_s1
            << ",\"mmcu_active_s2\":" << mmcu_s2
            << ",\"mmcu_active_s3\":" << mmcu_s3
            << ",\"mmcu_busy_s1\":" << mmcu_busy_s1
            << ",\"mmcu_busy_s2\":" << mmcu_busy_s2
            << ",\"mmcu_busy_s3\":" << mmcu_busy_s3
            << ",\"ggu_active_cycles\":" << ggu_active
            << ",\"ggu_overlapped_cycles\":" << ggu_overlapped
            << ",\"dram_read_beats\":" << dram_rd_beats
            << ",\"dram_write_beats\":" << dram_wr_beats
            << ",\"dram_read_bytes\":" << (dram_rd_beats * LPDDR4XModel::kBeatBytes)
            << ",\"dram_write_bytes\":" << (dram_wr_beats * LPDDR4XModel::kBeatBytes)
            << ",\"dram_stall_cycles\":" << dram_stalls
            << ",\"dram_row_hits\":" << ds.row_hits
            << ",\"dram_row_empty_miss\":" << ds.row_empty_miss
            << ",\"dram_row_conflicts\":" << ds.row_conflicts
            << ",\"fsdr_queries\":" << fsdr_queries
            << ",\"fsdr_hits\":" << fsdr_hits
            << ",\"fsdr_misses\":" << fsdr_misses
            << ",\"fsdr_local_rejects\":" << fsdr_rejects
            << ",\"fsdr_cands_full\":" << fsdr_cands_full
            << ",\"fsdr_cands_exec\":" << fsdr_cands_exec
            << ",\"saes_tiles_total\":" << saes_tiles
            << ",\"saes_l0_tiles\":" << saes_l0
            << ",\"saes_l1_tiles\":" << saes_l1
            << ",\"saes_full_tiles\":" << saes_full
            << ",\"gaussians_baseline\":" << gauss_base
            << ",\"gaussians_emitted\":" << gauss_emit
            << ",\"wall_seconds\":" << wall_sec
            << ",\"sim_kcycles_per_sec\":" << sim_kcps
            << "}\n";

  delete dut;
  return 0;
}
