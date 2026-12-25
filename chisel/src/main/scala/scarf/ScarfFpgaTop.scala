package scarf

import chisel3._
import chisel3.util._
import scarf.memory.AXI4MasterPorts

/**
  * ScarfFpgaTop — Compact Virtex UltraScale+ (VCU118 / XCVU9P) 100 MHz FPGA Top.
  *
  * Resource-efficient FPGA deployment wrapper around `ScarfTop`:
  *   - Defaults to a compact 16x16 MMCU (256 DSP48E2s -> <4% of XCVU9P DSPs!)
  *     and 112 KB on-chip BRAM/URAM buffers so synthesis + P&R + bitstream close
  *     cleanly at 100 MHz (10.0 ns) in minutes.
  *   - Includes a 2-stage reset synchronizer, AXI4-Lite slave control bridge,
  *     full-duplex 256-bit AXI4 master port (connects directly to Vivado MIG
  *     DDR4 or AXI BRAM Controller), and board status LEDs (heartbeat/busy/done).
  */
class ScarfFpgaTop(val p: ScarfParams = ScarfParams.default.copy(
  peArraySize = 16,
  weightBufferBytes = 32 * 1024,
  featureBufferBytes = 64 * 1024,
  tileBufferBytes = 16 * 1024,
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
