#pragma once

#include <array>
#include <cstdint>
#include <cstring>
#include <deque>
#include <vector>

/**
 * Cycle-accurate Micron LPDDR4X-4266 AXI4 memory model (1 GHz core clock).
 *
 * Physical geometry (dual-channel 64-bit LPDDR4X-4266 = 34.1 GB/s peak):
 *   - 2 channels x 8 banks = 16 banks
 *   - 2 KB row buffer per bank
 *   - 256-bit (32 B/beat) AXI4 bus @ 1 GHz = 32 GB/s burst transfer rate
 *   - JEDEC LPDDR4X-4266 timings (ns == cycles @ 1 GHz):
 *       tCL = 18, tRCD = 18, tRP = 18, tWR = 18
 */
class LPDDR4XModel {
public:
  static constexpr uint64_t kTCL  = 18;
  static constexpr uint64_t kTRCD = 18;
  static constexpr uint64_t kTRP  = 18;
  static constexpr uint64_t kTWR  = 18;
  static constexpr size_t   kNumBanks = 16;
  static constexpr size_t   kBeatBytes = 32; // 256-bit AXI4 data bus

  struct Stats {
    uint64_t read_reqs      = 0;
    uint64_t write_reqs     = 0;
    uint64_t read_beats     = 0;
    uint64_t write_beats    = 0;
    uint64_t row_hits       = 0;
    uint64_t row_empty_miss = 0;
    uint64_t row_conflicts  = 0;
  };

  explicit LPDDR4XModel(size_t dram_bytes) : mem_(dram_bytes, 0) {
    bank_open_.fill(false);
    bank_row_.fill(0);
    bank_free_cycle_.fill(0);
  }

  std::vector<uint8_t>& memory() { return mem_; }
  const std::vector<uint8_t>& memory() const { return mem_; }
  const Stats& stats() const { return stats_; }

  bool canAcceptRead() const { return !rd_active_; }
  bool canAcceptWrite() const { return !wr_active_ && !b_valid_; }

  void issueRead(uint32_t addr, uint8_t arlen, uint64_t cycle) {
    const uint64_t lat = accessLatency(addr, cycle, /*is_write=*/false);
    rd_active_      = true;
    rd_addr_        = addr;
    rd_total_beats_ = static_cast<uint32_t>(arlen) + 1;
    rd_beat_idx_    = 0;
    rd_ready_cycle_ = cycle + lat;
    stats_.read_reqs++;
  }

  bool readDataValid(uint64_t cycle) const {
    return rd_active_ && (cycle >= rd_ready_cycle_);
  }

  bool readDataLast() const {
    return rd_active_ && (rd_beat_idx_ + 1 >= rd_total_beats_);
  }

  void getReadBeat(uint32_t out_words[8]) const {
    const uint64_t byte_addr = static_cast<uint64_t>(rd_addr_) +
                               static_cast<uint64_t>(rd_beat_idx_) * kBeatBytes;
    if (byte_addr + kBeatBytes <= mem_.size()) {
      std::memcpy(out_words, mem_.data() + byte_addr, kBeatBytes);
    } else {
      std::memset(out_words, 0, kBeatBytes);
    }
  }

  void consumeReadBeat() {
    stats_.read_beats++;
    rd_beat_idx_++;
    if (rd_beat_idx_ >= rd_total_beats_) {
      rd_active_ = false;
    }
  }

  void issueWrite(uint32_t addr, uint8_t awlen, uint64_t cycle) {
    const uint64_t lat = accessLatency(addr, cycle, /*is_write=*/true);
    wr_active_      = true;
    wr_addr_        = addr;
    wr_total_beats_ = static_cast<uint32_t>(awlen) + 1;
    wr_beat_idx_    = 0;
    wr_ready_cycle_ = cycle + lat;
    stats_.write_reqs++;
  }

  bool writeDataReady(uint64_t cycle) const {
    return wr_active_ && (cycle >= wr_ready_cycle_);
  }

  void acceptWriteBeat(const uint32_t in_words[8], bool wlast, uint64_t cycle) {
    const uint64_t byte_addr = static_cast<uint64_t>(wr_addr_) +
                               static_cast<uint64_t>(wr_beat_idx_) * kBeatBytes;
    if (byte_addr + kBeatBytes <= mem_.size()) {
      std::memcpy(mem_.data() + byte_addr, in_words, kBeatBytes);
    }
    stats_.write_beats++;
    wr_beat_idx_++;
    if (wlast || wr_beat_idx_ >= wr_total_beats_) {
      wr_active_     = false;
      b_valid_       = true;
      b_ready_cycle_ = cycle + 1;
    }
  }

  bool writeRespValid(uint64_t cycle) const {
    return b_valid_ && (cycle >= b_ready_cycle_);
  }

  void consumeWriteResp() { b_valid_ = false; }

private:
  uint64_t accessLatency(uint32_t addr, uint64_t cycle, bool is_write) {
    // Bank/row mapping: 2 KB row (bits [10:0] column), 16 banks (bits [14:11]), row (bits [31:15])
    const size_t   bank = (addr >> 11) & 0xF;
    const uint32_t row  = (addr >> 15);
    uint64_t base_wait  = (cycle < bank_free_cycle_[bank]) ? (bank_free_cycle_[bank] - cycle) : 0;
    uint64_t lat = 0;

    if (!bank_open_[bank]) {
      lat = kTRCD + (is_write ? kTWR : kTCL);
      bank_open_[bank] = true;
      bank_row_[bank]  = row;
      stats_.row_empty_miss++;
    } else if (bank_row_[bank] == row) {
      lat = is_write ? (kTWR / 2) : kTCL;
      stats_.row_hits++;
    } else {
      lat = kTRP + kTRCD + (is_write ? kTWR : kTCL);
      bank_row_[bank] = row;
      stats_.row_conflicts++;
    }
    bank_free_cycle_[bank] = cycle + base_wait + lat;
    return base_wait + lat;
  }

  std::vector<uint8_t> mem_;
  std::array<bool, kNumBanks>     bank_open_;
  std::array<uint32_t, kNumBanks> bank_row_;
  std::array<uint64_t, kNumBanks> bank_free_cycle_;

  bool     rd_active_      = false;
  uint32_t rd_addr_        = 0;
  uint32_t rd_total_beats_ = 0;
  uint32_t rd_beat_idx_    = 0;
  uint64_t rd_ready_cycle_ = 0;

  bool     wr_active_      = false;
  uint32_t wr_addr_        = 0;
  uint32_t wr_total_beats_ = 0;
  uint32_t wr_beat_idx_    = 0;
  uint64_t wr_ready_cycle_ = 0;

  bool     b_valid_        = false;
  uint64_t b_ready_cycle_  = 0;

  Stats stats_;
};
