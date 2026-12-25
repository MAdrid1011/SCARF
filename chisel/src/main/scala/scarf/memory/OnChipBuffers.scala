package scarf.memory

import chisel3._
import chisel3.util._
import scarf.ScarfParams

/**
  * WeightBuffer — 128 KB On-Chip Weight SRAM (SyncReadMem).
  * Stores 256-bit (16 x Q4.12) words loaded via AXI4 bursts for MMCU weights.
  */
class WeightBuffer(p: ScarfParams) extends Module {
  val depth    = p.weightBufferBytes / p.axiBeatBytes // 128 KB / 32 B = 4096 words
  val addrBits = log2Ceil(depth)

  val io = IO(new Bundle {
    val wrEn   = Input(Bool())
    val wrAddr = Input(UInt(addrBits.W))
    val wrData = Input(UInt(p.axiDataWidth.W))

    val rdEn   = Input(Bool())
    val rdAddr = Input(UInt(addrBits.W))
    val rdData = Output(UInt(p.axiDataWidth.W))
  })

  val mem = SyncReadMem(depth, UInt(p.axiDataWidth.W))
  when(io.wrEn) {
    mem.write(io.wrAddr, io.wrData)
  }
  io.rdData := mem.read(io.rdAddr, io.rdEn)
}

/**
  * FeatureBuffer — 256 KB Dual-Bank Ping-Pong Feature SRAM (SyncReadMem).
  * Two 128 KB banks allow concurrent compute read (active bank) and DMA prefetch
  * or writeback (shadow bank), swapping atomically on tile/layer boundaries.
  */
class FeatureBuffer(p: ScarfParams) extends Module {
  val bankDepth = (p.featureBufferBytes / 2) / p.axiBeatBytes // 128 KB / 32 B = 4096 words/bank
  val addrBits  = log2Ceil(bankDepth)

  val io = IO(new Bundle {
    val bankSwap = Input(Bool())

    // Port A: Active compute port
    val compWrEn   = Input(Bool())
    val compRdEn   = Input(Bool())
    val compAddr   = Input(UInt(addrBits.W))
    val compWrData = Input(UInt(p.axiDataWidth.W))
    val compRdData = Output(UInt(p.axiDataWidth.W))

    // Port B: DMA prefetch / writeback port
    val dmaWrEn    = Input(Bool())
    val dmaRdEn    = Input(Bool())
    val dmaAddr    = Input(UInt(addrBits.W))
    val dmaWrData  = Input(UInt(p.axiDataWidth.W))
    val dmaRdData  = Output(UInt(p.axiDataWidth.W))
  })

  val bankSel = RegInit(false.B)
  when(io.bankSwap) {
    bankSel := !bankSel
  }

  val bank0 = SyncReadMem(bankDepth, UInt(p.axiDataWidth.W))
  val bank1 = SyncReadMem(bankDepth, UInt(p.axiDataWidth.W))

  // Bank 0 muxing
  val b0WrEn   = Mux(!bankSel, io.compWrEn, io.dmaWrEn)
  val b0RdEn   = Mux(!bankSel, io.compRdEn, io.dmaRdEn)
  val b0Addr   = Mux(!bankSel, io.compAddr, io.dmaAddr)
  val b0WrData = Mux(!bankSel, io.compWrData, io.dmaWrData)

  // Bank 1 muxing
  val b1WrEn   = Mux(bankSel, io.compWrEn, io.dmaWrEn)
  val b1RdEn   = Mux(bankSel, io.compRdEn, io.dmaRdEn)
  val b1Addr   = Mux(bankSel, io.compAddr, io.dmaAddr)
  val b1WrData = Mux(bankSel, io.compWrData, io.dmaWrData)

  when(b0WrEn) { bank0.write(b0Addr, b0WrData) }
  when(b1WrEn) { bank1.write(b1Addr, b1WrData) }

  val b0Rd = bank0.read(b0Addr, b0RdEn)
  val b1Rd = bank1.read(b1Addr, b1RdEn)

  val bankSelD1 = RegNext(bankSel, false.B)
  io.compRdData := Mux(!bankSelD1, b0Rd, b1Rd)
  io.dmaRdData  := Mux(!bankSelD1, b1Rd, b0Rd)
}

/**
  * TileBuffer — 64 KB Tile Scratchpad SRAM (SyncReadMem).
  * Holds the active 4x4 tile's 16 x 128-D Q4.12 features (4 KB), intermediate
  * cost-volume logits, regressed depths, and raw Gaussian attributes.
  */
class TileBuffer(p: ScarfParams) extends Module {
  val depth    = p.tileBufferBytes / p.axiBeatBytes // 64 KB / 32 B = 2048 words
  val addrBits = log2Ceil(depth)

  val io = IO(new Bundle {
    val wrEn   = Input(Bool())
    val wrAddr = Input(UInt(addrBits.W))
    val wrData = Input(UInt(p.axiDataWidth.W))

    val rdEn   = Input(Bool())
    val rdAddr = Input(UInt(addrBits.W))
    val rdData = Output(UInt(p.axiDataWidth.W))
  })

  val mem = SyncReadMem(depth, UInt(p.axiDataWidth.W))
  when(io.wrEn) {
    mem.write(io.wrAddr, io.wrData)
  }
  io.rdData := mem.read(io.rdAddr, io.rdEn)
}
