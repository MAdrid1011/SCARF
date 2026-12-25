package scarf.control

import chisel3._
import chisel3.util._
import scarf.{ScarfParams, RuntimeConfig, PerfCounters, FixedPoint}

/**
  * ConfigRegs — Clean MMIO Configuration & Performance Counter Register File.
  *
  * Address Map (word-aligned byte offsets, 12-bit address space):
  *   0x000: CTRL             [0]=startPulse, [1]=frameFlushFSDR
  *   0x004: STATUS (RO)      [0]=busy, [1]=done, [3:2]=activeStage
  *   0x008: INST_BASE_ADDR
  *   0x00C: INST_COUNT
  *   0x010: FSDR_CFG         [0]=en, [5:1]=hammingThresh, [8:6]=contractShift, [18:9]=gammaQ10
  *   0x014: SAES_CFG         [0]=en, [5:1]=tileSize, [10:6]=l0Anchors, [15:11]=l1Anchors
  *   0x018: SAES_FEAT_VAR_TH (Q8.24)
  *   0x01C: SAES_DEPTH_VAR_TH(Q16.16)
  *   0x020: SAES_BETAS       [15:0]=invBetaXSqQ8, [31:16]=invBetaFSqQ8
  *   0x024: SAES_INV_BETA_D  [15:0]=invBetaDQ8
  *   0x028: TILE_FEAT_BASE
  *   0x02C: TGT_FEAT_BASE
  *   0x030: DEPTH_CAND_BASE
  *   0x034: GAUSS_OUT_BASE
  *   0x038: TILE_UNET_K      [15:0]=tileUnetK, [31:16]=tileS3HeadK
  *   0x03C: TILE_S3_CFG      [15:0]=tileS3HeadN, [18:16]=shDegree, [22:19]=numViews
  *   0x040..0x04C: CAM_INV_FX, CAM_INV_FY, CAM_CX, CAM_CY (Q16.16)
  *   0x050..0x07C: CAM_EXTRINSICS[0..11] (Q16.16)
  *
  *   0x100..0x17C: Read-only 64-bit / 32-bit Hardware Performance Counters!
  */
class ConfigRegs(p: ScarfParams) extends Module {
  val io = IO(new Bundle {
    val wrEn   = Input(Bool())
    val wrAddr = Input(UInt(12.W))
    val wrData = Input(UInt(32.W))

    val rdAddr = Input(UInt(12.W))
    val rdData = Output(UInt(32.W))

    // Control pulses
    val startPulse = Output(Bool())
    val flushFSDR  = Output(Bool())

    // Status inputs
    val busy        = Input(Bool())
    val done        = Input(Bool())
    val activeStage = Input(UInt(2.W))
    val perf        = Input(new PerfCounters)

    // Decoded runtime configuration
    val config = Output(new RuntimeConfig(p))
  })

  val cfg = RegInit({
    val init = Wire(new RuntimeConfig(p))
    init.instBaseAddr        := 0.U
    init.instCount           := 0.U
    init.fsdrEnabled         := true.B
    init.fsdrHammingThresh   := 3.U
    init.fsdrContractShift   := 2.U      // R = 4 => D / 4
    init.fsdrDepthGammaQ10   := 102.U    // ~0.10 in Q0.10
    init.saesEnabled         := true.B
    init.saesTileSize        := 4.U
    // Default tau_f = 0.20 in Q8.24 = round(0.20 * 2^24) = 3355443
    init.saesFeatVarThresh   := 3355443.U
    // Default tau_d = 0.10 => tau_d^2 = 0.01 in Q16.16 = round(0.01 * 65536) = 655
    init.saesDepthVarThresh  := 655.U
    init.saesL0Anchors       := 4.U
    init.saesL1Anchors       := 8.U
    init.saesInvBetaXSqQ8    := 1024.U   // 1 / 0.5^2 = 4.0 in Q8.8
    init.saesInvBetaFSqQ8    := 25600.U  // 1 / 0.1^2 = 100.0 in Q8.8
    init.saesInvBetaDQ8      := 256.U    // 1 / 1.0 = 1.0 in Q8.8
    init.tileFeatBaseAddr    := 0.U
    init.tgtFeatBaseAddr     := 0.U
    init.depthCandBaseAddr   := 0.U
    init.gaussianOutBaseAddr := 0.U
    init.tileUnetK           := 128.U
    init.tileS3HeadK         := 128.U
    init.tileS3HeadN         := 96.U
    init.shDegree            := 4.U
    init.numViews            := 2.U
    // Default identity pinhole camera (fx=fy=256 => inv_f = 1/256 = 256 in Q16.16, cx=cy=128)
    init.camInvFx            := 256.S(32.W)
    init.camInvFy            := 256.S(32.W)
    init.camCx               := (128 << 16).S(32.W)
    init.camCy               := (128 << 16).S(32.W)
    for (i <- 0 until 12) {
      init.camExtrinsics(i) := (if (i == 0 || i == 4 || i == 8) FixedPoint.Q16_16_ONE.S(32.W) else 0.S(32.W))
    }
    init
  })

  val startReg = RegInit(false.B)
  val flushReg = RegInit(false.B)
  startReg := false.B
  flushReg := false.B

  when(io.wrEn) {
    switch(io.wrAddr) {
      is("h000".U) {
        startReg := io.wrData(0)
        flushReg := io.wrData(1)
      }
      is("h008".U) { cfg.instBaseAddr := io.wrData }
      is("h00C".U) { cfg.instCount    := io.wrData(15, 0) }
      is("h010".U) {
        cfg.fsdrEnabled       := io.wrData(0)
        cfg.fsdrHammingThresh := io.wrData(5, 1)
        cfg.fsdrContractShift := io.wrData(8, 6)
        cfg.fsdrDepthGammaQ10 := io.wrData(18, 9)
      }
      is("h014".U) {
        cfg.saesEnabled   := io.wrData(0)
        cfg.saesTileSize  := io.wrData(5, 1)
        cfg.saesL0Anchors := io.wrData(10, 6)
        cfg.saesL1Anchors := io.wrData(15, 11)
      }
      is("h018".U) { cfg.saesFeatVarThresh  := io.wrData }
      is("h01C".U) { cfg.saesDepthVarThresh := io.wrData }
      is("h020".U) {
        cfg.saesInvBetaXSqQ8 := io.wrData(15, 0)
        cfg.saesInvBetaFSqQ8 := io.wrData(31, 16)
      }
      is("h024".U) { cfg.saesInvBetaDQ8 := io.wrData(15, 0) }
      is("h028".U) { cfg.tileFeatBaseAddr    := io.wrData }
      is("h02C".U) { cfg.tgtFeatBaseAddr     := io.wrData }
      is("h030".U) { cfg.depthCandBaseAddr   := io.wrData }
      is("h034".U) { cfg.gaussianOutBaseAddr := io.wrData }
      is("h038".U) {
        cfg.tileUnetK   := io.wrData(15, 0)
        cfg.tileS3HeadK := io.wrData(31, 16)
      }
      is("h03C".U) {
        cfg.tileS3HeadN := io.wrData(15, 0)
        cfg.shDegree    := io.wrData(18, 16)
        cfg.numViews    := io.wrData(22, 19)
      }
      is("h040".U) { cfg.camInvFx := io.wrData.asSInt }
      is("h044".U) { cfg.camInvFy := io.wrData.asSInt }
      is("h048".U) { cfg.camCx    := io.wrData.asSInt }
      is("h04C".U) { cfg.camCy    := io.wrData.asSInt }
    }
    for (i <- 0 until 12) {
      when(io.wrAddr === ("h050".U + (i * 4).U)) {
        cfg.camExtrinsics(i) := io.wrData.asSInt
      }
    }
  }

  io.startPulse := startReg
  io.flushFSDR  := flushReg
  io.config     := cfg

  // ── MMIO Readback (Status + Performance Counters) ──
  io.rdData := MuxLookup(io.rdAddr, 0.U(32.W))(Seq(
    "h004".U -> Cat(0.U(28.W), io.activeStage, io.done, io.busy),
    "h008".U -> cfg.instBaseAddr,
    "h00C".U -> cfg.instCount.pad(32),
    "h100".U -> io.perf.totalCycles(31, 0),
    "h104".U -> io.perf.totalCycles(63, 32),
    "h108".U -> io.perf.s1Cycles(31, 0),
    "h10C".U -> io.perf.s1Cycles(63, 32),
    "h110".U -> io.perf.s2Cycles(31, 0),
    "h114".U -> io.perf.s2Cycles(63, 32),
    "h118".U -> io.perf.s3Cycles(31, 0),
    "h11C".U -> io.perf.s3Cycles(63, 32),
    "h120".U -> io.perf.s4TailCycles(31, 0),
    "h124".U -> io.perf.s4TailCycles(63, 32),
    "h128".U -> io.perf.mmcuActiveS1(31, 0),
    "h12C".U -> io.perf.mmcuActiveS1(63, 32),
    "h130".U -> io.perf.mmcuActiveS2(31, 0),
    "h134".U -> io.perf.mmcuActiveS2(63, 32),
    "h138".U -> io.perf.mmcuActiveS3(31, 0),
    "h13C".U -> io.perf.mmcuActiveS3(63, 32),
    "h140".U -> io.perf.gguActiveCycles(31, 0),
    "h144".U -> io.perf.gguOverlappedCycles(31, 0),
    "h148".U -> io.perf.dramReadBeats(31, 0),
    "h14C".U -> io.perf.dramReadBeats(63, 32),
    "h150".U -> io.perf.dramWriteBeats(31, 0),
    "h154".U -> io.perf.dramWriteBeats(63, 32),
    "h158".U -> io.perf.dramStallCycles(31, 0),
    "h15C".U -> io.perf.fsdrQueries,
    "h160".U -> io.perf.fsdrHits,
    "h164".U -> io.perf.fsdrMisses,
    "h168".U -> io.perf.fsdrLocalRejects,
    "h16C".U -> io.perf.fsdrCandsFull(31, 0),
    "h170".U -> io.perf.fsdrCandsExec(31, 0),
    "h174".U -> io.perf.saesTilesTotal,
    "h178".U -> io.perf.saesL0Tiles,
    "h17C".U -> io.perf.saesL1Tiles,
    "h180".U -> io.perf.saesFullTiles,
    "h184".U -> io.perf.gaussiansBaseline,
    "h188".U -> io.perf.gaussiansEmitted,
    "h18C".U -> io.perf.mmcuBusyS1(31, 0),
    "h190".U -> io.perf.mmcuBusyS2(31, 0),
    "h194".U -> io.perf.mmcuBusyS3(31, 0),
  ))
}
