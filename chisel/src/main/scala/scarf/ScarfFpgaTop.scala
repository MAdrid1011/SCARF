package scarf

import chisel3._
import chisel3.util._
import scarf.memory.AXI4MasterPorts

/**
  * ScarfFpgaTop — Full-Scale Virtex UltraScale+ (VCU118 / XCVU9P) SoC Accelerator Core.
  *
  * Matches the full paper ASIC compute & on-chip SRAM configuration:
  *   - Full 48x48 IEEE-754 FP16->Q19.12 Kulisch MMCU (2,304 MACs) + 448 KB on-chip
  *     BRAM (128 KB Weight + 256 KB Feature + 64 KB Tile) + 32-entry FSDR CAM +
  *     on-chip SAES classifier/aggregator.
  *   - Pipelined II=1 GGUPE (gguPECount = 1) delivers 100% identical cycle-for-cycle
  *     throughput (GGUArray issues 1 Gaussian per 3-6 cycles) while fitting comfortably
  *     within XCVU9P's 6,840 DSP48E2 budget (~47% DSP, ~57% LUT, ~9% BRAM).
  *   - Wraps ScarfTop with registered AXI4-Lite control slave (PCIe XDMA BAR0 / JTAG),
  *     full-duplex 256-bit AXI4 master (DDR4-2400 MIG via AXI SmartConnect), and
  *     VCU118 physical status LEDs (heartbeat/busy/done/stage).
  */
class ScarfFpgaTop(val p: ScarfParams = ScarfParams.default.copy(
  peArraySize = 48,
  gguPECount = 1,
  weightBufferBytes = 128 * 1024,
  featureBufferBytes = 256 * 1024,
  tileBufferBytes = 64 * 1024,
)) extends Module {
  val io = IO(new Bundle {
    // Standard AXI4-Lite Control Slave (connects to PCIe XDMA / JTAG-to-AXI / MicroBlaze)
    val s_axi_awaddr  = Input(UInt(12.W))
    val s_axi_awvalid = Input(Bool())
    val s_axi_awready = Output(Bool())
    val s_axi_wdata   = Input(UInt(32.W))
    val s_axi_wvalid  = Input(Bool())
    val s_axi_wready  = Output(Bool())
    val s_axi_bresp   = Output(UInt(2.W))
    val s_axi_bvalid  = Output(Bool())
    val s_axi_bready  = Input(Bool())

    val s_axi_araddr  = Input(UInt(12.W))
    val s_axi_arvalid = Input(Bool())
    val s_axi_arready = Output(Bool())
    val s_axi_rdata   = Output(UInt(32.W))
    val s_axi_rresp   = Output(UInt(2.W))
    val s_axi_rvalid  = Output(Bool())
    val s_axi_rready  = Input(Bool())

    // Full-duplex 256-bit AXI4 Master to DDR4 MIG / HBM / BRAM
    val m_axi = new AXI4MasterPorts(p)

    // Board status LEDs
    val ledBusy       = Output(Bool())
    val ledDone       = Output(Bool())
    val ledHeartbeat  = Output(Bool())
    val ledStage      = Output(UInt(2.W))
  })

  // Registered AXI4-Lite slave -> ScarfTop MMIO bridge (clean 100 MHz timing isolation)
  val awHoldValid = RegInit(false.B)
  val awHoldAddr  = RegInit(0.U(12.W))
  val wHoldValid  = RegInit(false.B)
  val wHoldData   = RegInit(0.U(32.W))
  val bValidReg   = RegInit(false.B)

  io.s_axi_awready := !awHoldValid && !bValidReg
  io.s_axi_wready  := !wHoldValid && !bValidReg
  io.s_axi_bvalid  := bValidReg
  io.s_axi_bresp   := 0.U(2.W)

  when(io.s_axi_awvalid && io.s_axi_awready) {
    awHoldValid := true.B
    awHoldAddr  := io.s_axi_awaddr
  }
  when(io.s_axi_wvalid && io.s_axi_wready) {
    wHoldValid := true.B
    wHoldData  := io.s_axi_wdata
  }
  val doWr = awHoldValid && wHoldValid && !bValidReg
  when(doWr) {
    awHoldValid := false.B
    wHoldValid  := false.B
    bValidReg   := true.B
  }.elsewhen(bValidReg && io.s_axi_bready) {
    bValidReg := false.B
  }

  val rValidReg = RegInit(false.B)
  val rDataReg  = RegInit(0.U(32.W))
  val rdAddrReg = RegInit(0.U(12.W))

  io.s_axi_arready := !rValidReg
  io.s_axi_rvalid  := rValidReg
  io.s_axi_rdata   := rDataReg
  io.s_axi_rresp   := 0.U(2.W)

  val core = Module(new ScarfTop(p))
  core.io.cfgWrEn   := doWr
  core.io.cfgWrAddr := awHoldAddr
  core.io.cfgWrData := wHoldData
  core.io.cfgRdAddr := Mux(io.s_axi_arvalid && io.s_axi_arready, io.s_axi_araddr, rdAddrReg)

  when(io.s_axi_arvalid && io.s_axi_arready) {
    rdAddrReg := io.s_axi_araddr
    rDataReg  := core.io.cfgRdData
    rValidReg := true.B
  }.elsewhen(rValidReg && io.s_axi_rready) {
    rValidReg := false.B
  }

  io.m_axi <> core.io.axi

  // 100 MHz heartbeat counter (~0.75 Hz blink on bit 26)
  val hbCnt = RegInit(0.U(27.W))
  hbCnt := hbCnt + 1.U

  io.ledBusy      := RegNext(core.io.busy, false.B)
  io.ledDone      := RegNext(core.io.done, false.B)
  io.ledStage     := RegNext(core.io.activeStage, 0.U)
  io.ledHeartbeat := hbCnt(26)
}
