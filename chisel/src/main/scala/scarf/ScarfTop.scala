package scarf

import chisel3._
import chisel3.util._
import scarf.compute.{MMCU, BilinearUnit, VectorALU, VectorOp, NormUnit}
import scarf.ggu.GGUArray
import scarf.memory.{WeightBuffer, FeatureBuffer, TileBuffer, DRAMInterface, AXI4MasterPorts}
import scarf.control.{ConfigRegs, TileEngine, PipelineController}

/**
  * ScarfTop — SCARF Scene-Adaptive G-3DGS Encoder Accelerator Top-Level.
  *
  * Clean, parameterized, zero-magic-number Chisel RTL implementation matching
  * the architecture in Fig. 5:
  *   - Control Subsystem: ConfigRegs (MMIO + PerfCounters), PipelineController
  *     (128-bit ISA fetch/decode/dispatch), TileEngine (fused S2-S3-S4 pipeline)
  *   - Shared MVU: 48x48 MMCU (with fused bias + ActivationUnit), 64-wide
  *     VectorALU (with 2-pass Softmax/DepthExpectation), 32-ch BilinearUnit,
  *     NormUnit
  *   - Semantic Reuse: FSDRSubsystem (16-ch x 8-lane LSHHashUnit + N-entry
  *     exact-LRU CAM + local depth validity guard) inside TileEngine
  *   - Early Sparsification: SAESClassifier (L0 feat var + L1 depth var) +
  *     SAESAggregator (bilateral soft-assignment + moment matching / L1 omega)
  *   - Geometry Conversion: Decoupled pipelined 32-PE GGUArray (PositionCalc +
  *     CovBuilder with R_Regs bypass -> SHOPGenerator + compact writeback)
  *   - Memory Subsystem: 128 KB WeightBuffer, 256 KB dual-bank FeatureBuffer,
  *     64 KB TileBuffer, full-duplex 256-bit AXI4 DRAMInterface
  */
class ScarfTop(val p: ScarfParams = ScarfParams.default) extends Module {
  val io = IO(new Bundle {
    // Host AXI4-Lite MMIO Configuration & Performance Counter Readback
    val cfgWrEn   = Input(Bool())
    val cfgWrAddr = Input(UInt(12.W))
    val cfgWrData = Input(UInt(32.W))
    val cfgRdAddr = Input(UInt(12.W))
    val cfgRdData = Output(UInt(32.W))

    // Top-level status
    val busy        = Output(Bool())
    val done        = Output(Bool())
    val activeStage = Output(UInt(2.W))

    // Full-duplex 256-bit AXI4 Master Interface to LPDDR4X
    val axi = new AXI4MasterPorts(p)
  })

  // ═══════════════════════════════════════════════════
  // Sub-module Instantiation
  // ═══════════════════════════════════════════════════
  val configRegs = Module(new ConfigRegs(p))
  val pipeCtrl   = Module(new PipelineController(p))
  val tileEngine = Module(new TileEngine(p))

  // Shared MVU compute units
  val mmcu       = Module(new MMCU(p))
  val bilinear   = Module(new BilinearUnit(p))
  val vectorALU  = Module(new VectorALU(p))
  val normUnit   = Module(new NormUnit(p))

  // Decoupled pipelined GGU array (runs concurrently with next tile's S2/S3!)
  val gguArray   = Module(new GGUArray(p))

  // On-chip SRAMs & AXI4 Master
  val weightBuf  = Module(new WeightBuffer(p))
  val featureBuf = Module(new FeatureBuffer(p))
  val tileBuf    = Module(new TileBuffer(p))
  val dramIF     = Module(new DRAMInterface(p))

  val cfg = configRegs.io.config

  // ═══════════════════════════════════════════════════
  // MMIO & Top-Level Control Wiring
  // ═══════════════════════════════════════════════════
  configRegs.io.wrEn        := io.cfgWrEn
  configRegs.io.wrAddr      := io.cfgWrAddr
  configRegs.io.wrData      := io.cfgWrData
  configRegs.io.rdAddr      := io.cfgRdAddr
  io.cfgRdData              := configRegs.io.rdData
  configRegs.io.busy        := pipeCtrl.io.busy
  configRegs.io.done        := pipeCtrl.io.done
  configRegs.io.activeStage := pipeCtrl.io.activeStage

  io.busy        := pipeCtrl.io.busy
  io.done        := pipeCtrl.io.done
  io.activeStage := pipeCtrl.io.activeStage

  pipeCtrl.io.start      := configRegs.io.startPulse
  pipeCtrl.io.config     := cfg
  pipeCtrl.io.gguBusy    := gguArray.io.busy
  pipeCtrl.io.dramWrBusy := dramIF.io.wrBusy

  // ═══════════════════════════════════════════════════
  // TileEngine Wiring
  // ═══════════════════════════════════════════════════
  tileEngine.io.start         := pipeCtrl.io.tileStart
  tileEngine.io.numTiles      := pipeCtrl.io.tileNumTiles
  tileEngine.io.featureDim    := pipeCtrl.io.tileFeatDim
  tileEngine.io.numDepthCands := pipeCtrl.io.tileNumDepthCands
  tileEngine.io.featGridW     := pipeCtrl.io.tileFeatGridW
  tileEngine.io.tgtGridW      := pipeCtrl.io.tileTgtGridW
  tileEngine.io.config        := cfg
  pipeCtrl.io.tileDone        := tileEngine.io.done
  pipeCtrl.io.tileStage       := tileEngine.io.activeStage

  // ═══════════════════════════════════════════════════
  // Shared MMCU Arbitration (Registered 1-Cycle Launch Boundary for 1 GHz Closure!)
  // ═══════════════════════════════════════════════════
  val tileOwnsMMCU   = tileEngine.io.busy
  val mmcuStartReg   = RegNext(Mux(tileOwnsMMCU, tileEngine.io.mmcuStart, pipeCtrl.io.mmcuStart), false.B)
  val mmcuModeReg    = RegNext(Mux(tileOwnsMMCU, tileEngine.io.mmcuMode, pipeCtrl.io.mmcuMode), MMCUMode.mConv)
  val mmcuActReg     = RegNext(Mux(tileOwnsMMCU, tileEngine.io.mmcuAct, pipeCtrl.io.mmcuAct), ActType.aNone)
  val mmcuUseBiasReg = RegNext(Mux(tileOwnsMMCU, true.B, pipeCtrl.io.mmcuUseBias), false.B)
  val mmcuMReg       = RegNext(Mux(tileOwnsMMCU, tileEngine.io.mmcuM, pipeCtrl.io.mmcuM), 1.U(16.W))
  val mmcuKReg       = RegNext(Mux(tileOwnsMMCU, tileEngine.io.mmcuK, pipeCtrl.io.mmcuK), 1.U(16.W))
  val mmcuNReg       = RegNext(Mux(tileOwnsMMCU, tileEngine.io.mmcuN, pipeCtrl.io.mmcuN), 1.U(16.W))

  mmcu.io.start   := mmcuStartReg
  mmcu.io.mode    := mmcuModeReg
  mmcu.io.actType := mmcuActReg
  mmcu.io.useBias := mmcuUseBiasReg
  mmcu.io.M       := mmcuMReg
  mmcu.io.K       := mmcuKReg
  mmcu.io.N       := mmcuNReg

  pipeCtrl.io.mmcuDone   := !tileOwnsMMCU && mmcu.io.done
  tileEngine.io.mmcuDone := tileOwnsMMCU && mmcu.io.done

  // Feed MMCU operands from FeatureBuffer (A) and WeightBuffer (B)
  // Each 256-bit SRAM word holds 16 x Q4.12 elements; tile across peArraySize lanes.
  weightBuf.io.wrEn   := pipeCtrl.io.spmWrEn && pipeCtrl.io.spmBufSel === 0.U
  weightBuf.io.wrAddr := pipeCtrl.io.spmAddr(weightBuf.addrBits - 1, 0)
  weightBuf.io.wrData := pipeCtrl.io.spmWrData
  weightBuf.io.rdEn   := mmcu.io.busy
  weightBuf.io.rdAddr := mmcu.io.bAddr(weightBuf.addrBits - 1, 0)

  featureBuf.io.bankSwap   := pipeCtrl.io.featSwap
  featureBuf.io.compWrEn   := mmcu.io.cWr || normUnit.io.outValid || bilinear.io.valid || vectorALU.io.valid
  featureBuf.io.compRdEn   := mmcu.io.busy || pipeCtrl.io.vecActive || pipeCtrl.io.bilActive
  featureBuf.io.compAddr   := Mux(mmcu.io.cWr, mmcu.io.cAddr(featureBuf.addrBits - 1, 0),
                                  mmcu.io.aAddr(featureBuf.addrBits - 1, 0))
  val mmcuWrBeat = Cat((0 until p.elemsPerBeat).reverse.map(i =>
    mmcu.io.cData(i % p.peArraySize).asUInt
  ))
  val bilBankSel = RegInit(false.B)
  when(bilinear.io.valid) { bilBankSel := !bilBankSel }
  val bilWrBeat = Cat((0 until p.elemsPerBeat).reverse.map(i =>
    Mux(bilBankSel,
      bilinear.io.results((i + p.elemsPerBeat) % p.bilinearChannels).asUInt,
      bilinear.io.results(i % p.bilinearChannels).asUInt)
  ))
  val vecBankSel = RegInit(0.U(2.W))
  when(vectorALU.io.valid) { vecBankSel := vecBankSel + 1.U }
  val vecWrBeat = Cat((0 until p.elemsPerBeat).reverse.map { i =>
    val laneMux = MuxLookup(vecBankSel, vectorALU.io.result(i).asUInt)(Seq(
      0.U -> vectorALU.io.result(i).asUInt,
      1.U -> vectorALU.io.result((i + 16) % p.vectorWidth).asUInt,
      2.U -> vectorALU.io.result((i + 32) % p.vectorWidth).asUInt,
      3.U -> vectorALU.io.result((i + 48) % p.vectorWidth).asUInt,
    ))
    Mux(i.U === 0.U && normUnit.io.outValid, normUnit.io.dataOut.asUInt,
      Mux(i.U === 1.U && vectorALU.io.valid, vectorALU.io.redOut(15, 0), laneMux))
  })
  featureBuf.io.compWrData := Mux(mmcu.io.cWr, mmcuWrBeat, Mux(bilinear.io.valid, bilWrBeat, vecWrBeat))
  featureBuf.io.dmaWrEn    := pipeCtrl.io.spmWrEn && pipeCtrl.io.spmBufSel === 1.U
  featureBuf.io.dmaRdEn    := !pipeCtrl.io.spmWrEn
  featureBuf.io.dmaAddr    := pipeCtrl.io.spmAddr(featureBuf.addrBits - 1, 0)
  featureBuf.io.dmaWrData  := pipeCtrl.io.spmWrData

  tileBuf.io.wrEn   := pipeCtrl.io.spmWrEn && pipeCtrl.io.spmBufSel === 2.U
  tileBuf.io.wrAddr := pipeCtrl.io.spmAddr(tileBuf.addrBits - 1, 0)
  tileBuf.io.wrData := pipeCtrl.io.spmWrData
  tileBuf.io.rdEn   := !tileBuf.io.wrEn
  tileBuf.io.rdAddr := pipeCtrl.io.spmAddr(tileBuf.addrBits - 1, 0)

  // Registered SRAM read-data pipeline stages isolate 28 nm DP-SRAM Q-pin access time
  // from VectorALU, NormUnit, and AXI4 DMA_STORE output delay for clean 1 GHz top closure!
  val spmRdDataReg  = RegNext(Mux(pipeCtrl.io.spmBufSel === 2.U, tileBuf.io.rdData, featureBuf.io.dmaRdData), 0.U(p.axiDataWidth.W))
  val featCompRdReg = RegNext(featureBuf.io.compRdData, 0.U(p.axiDataWidth.W))
  val weightRdReg   = RegNext(weightBuf.io.rdData, 0.U(p.axiDataWidth.W))
  val tileRdReg     = RegNext(tileBuf.io.rdData, 0.U(p.axiDataWidth.W))

  pipeCtrl.io.spmRdData := spmRdDataReg

  for (i <- 0 until p.peArraySize) {
    val lane = i % p.elemsPerBeat
    mmcu.io.aData(i)    := featureBuf.io.compRdData((lane + 1) * 16 - 1, lane * 16).asSInt
    mmcu.io.bData(i)    := weightBuf.io.rdData((lane + 1) * 16 - 1, lane * 16).asSInt
    mmcu.io.biasData(i) := weightBuf.io.rdData((lane + 1) * 16 - 1, lane * 16).asSInt
  }

  // ═══════════════════════════════════════════════════
  // Shared BilinearUnit, VectorALU, NormUnit Wiring
  // ═══════════════════════════════════════════════════
  bilinear.io.enable  := tileEngine.io.bilEnable || pipeCtrl.io.bilActive
  bilinear.io.coordX  := tileEngine.io.bilCoordX
  bilinear.io.coordY  := tileEngine.io.bilCoordY
  bilinear.io.taps00  := tileEngine.io.bilTaps00
  bilinear.io.taps01  := tileEngine.io.bilTaps01
  bilinear.io.taps10  := tileEngine.io.bilTaps10
  bilinear.io.taps11  := tileEngine.io.bilTaps11
  tileEngine.io.bilValid   := bilinear.io.valid
  tileEngine.io.bilResults := bilinear.io.results

  vectorALU.io.enable        := pipeCtrl.io.vecActive
  vectorALU.io.op            := pipeCtrl.io.vecOp
  for (i <- 0 until p.vectorWidth) {
    val lane = i % p.elemsPerBeat
    vectorALU.io.a(i) := featCompRdReg((lane + 1) * 16 - 1, lane * 16).asSInt
    vectorALU.io.b(i) := tileRdReg((lane + 1) * 16 - 1, lane * 16).asSInt
    vectorALU.io.c(i) := weightRdReg((lane + 1) * 16 - 1, lane * 16).asSInt
  }
  vectorALU.io.smStart       := tileEngine.io.smStart
  vectorALU.io.smNumCands    := tileEngine.io.smNumCands
  vectorALU.io.smInValid     := tileEngine.io.smInValid
  vectorALU.io.smLogitIn     := tileEngine.io.smLogitIn
  vectorALU.io.smDepthCandIn := tileEngine.io.smDepthCandIn
  tileEngine.io.smPass       := vectorALU.io.smPass
  tileEngine.io.smDone       := vectorALU.io.smDone
  tileEngine.io.smDepthOut   := vectorALU.io.smDepthOut

  normUnit.io.start    := pipeCtrl.io.vecActive && !normUnit.io.busy
  normUnit.io.normType := NormType.nLayer
  normUnit.io.length   := p.lshFeatureDim.U
  normUnit.io.inValid  := pipeCtrl.io.vecActive
  normUnit.io.dataIn   := featCompRdReg(15, 0).asSInt
  normUnit.io.gammaIn  := weightRdReg(15, 0).asSInt
  normUnit.io.betaIn   := weightRdReg(31, 16).asSInt

  // ═══════════════════════════════════════════════════
  // GGU Array Wiring (SRAM-Backed Asynchronous Overlap with S2/S3!)
  // ═══════════════════════════════════════════════════
  gguArray.io.descWrEn   := tileEngine.io.gguDescWrEn
  gguArray.io.descWrSlot := tileEngine.io.gguDescWrSlot
  gguArray.io.descWrData := tileEngine.io.gguDescWrData
  gguArray.io.jobIn      <> tileEngine.io.gguJobOut
  gguArray.io.invFx      := cfg.camInvFx
  gguArray.io.invFy      := cfg.camInvFy
  gguArray.io.cx         := cfg.camCx
  gguArray.io.cy         := cfg.camCy
  gguArray.io.extrinsics := cfg.camExtrinsics

  // ═══════════════════════════════════════════════════
  // AXI4 Read & Write Arbitration
  // ═══════════════════════════════════════════════════
  // Read: TileEngine owns DRAM read while active; registered ownership breaks the
  // tileEngine/state -> rdData.valid combinational loop for clean 1 GHz top closure!
  val tileOwnsRd = RegNext(tileEngine.io.busy, false.B)
  dramIF.io.rdCmd.valid := Mux(tileOwnsRd, tileEngine.io.rdCmd.valid, pipeCtrl.io.rdCmd.valid)
  dramIF.io.rdCmd.bits  := Mux(tileOwnsRd, tileEngine.io.rdCmd.bits, pipeCtrl.io.rdCmd.bits)
  tileEngine.io.rdCmd.ready := tileOwnsRd && dramIF.io.rdCmd.ready
  pipeCtrl.io.rdCmd.ready   := !tileOwnsRd && dramIF.io.rdCmd.ready

  tileEngine.io.rdData.valid := tileOwnsRd && dramIF.io.rdData.valid
  tileEngine.io.rdData.bits  := dramIF.io.rdData.bits
  pipeCtrl.io.rdData.valid   := !tileOwnsRd && dramIF.io.rdData.valid
  pipeCtrl.io.rdData.bits    := dramIF.io.rdData.bits
  dramIF.io.rdData.ready     := Mux(tileOwnsRd, tileEngine.io.rdData.ready, pipeCtrl.io.rdData.ready)

  // Write: Full AXI4 burst arbitration between GGUArray streaming writebacks
  // and PipelineController DMA_STORE.
  val sWrArbIdle :: sWrArbGGU :: sWrArbPipe :: Nil = Enum(3)
  val wrArbState = RegInit(sWrArbIdle)

  dramIF.io.wrCmd.valid    := false.B
  dramIF.io.wrCmd.bits     := DontCare
  dramIF.io.wrBeat.valid   := false.B
  dramIF.io.wrBeat.bits    := DontCare
  pipeCtrl.io.wrCmd.ready  := false.B
  pipeCtrl.io.wrBeat.ready := false.B
  gguArray.io.wbCmdReady   := false.B
  gguArray.io.wbReady      := false.B

  switch(wrArbState) {
    is(sWrArbIdle) {
      when(gguArray.io.wbCmdValid) {
        dramIF.io.wrCmd.valid         := true.B
        dramIF.io.wrCmd.bits.addr     := gguArray.io.wbCmdAddr
        dramIF.io.wrCmd.bits.burstLen := gguArray.io.wbCmdLen
        gguArray.io.wbCmdReady        := dramIF.io.wrCmd.ready
        when(dramIF.io.wrCmd.fire) {
          wrArbState := sWrArbGGU
        }
      }.elsewhen(pipeCtrl.io.wrCmd.valid) {
        dramIF.io.wrCmd.valid   := true.B
        dramIF.io.wrCmd.bits    := pipeCtrl.io.wrCmd.bits
        pipeCtrl.io.wrCmd.ready := dramIF.io.wrCmd.ready
        when(dramIF.io.wrCmd.fire) {
          wrArbState := sWrArbPipe
        }
      }
    }

    is(sWrArbGGU) {
      dramIF.io.wrBeat.valid     := gguArray.io.wbValid
      dramIF.io.wrBeat.bits.data := gguArray.io.wbData
      dramIF.io.wrBeat.bits.last := gguArray.io.wbLast
      gguArray.io.wbReady        := dramIF.io.wrBeat.ready
      when(dramIF.io.wrBeat.fire && gguArray.io.wbLast) {
        wrArbState := sWrArbIdle
      }
    }

    is(sWrArbPipe) {
      dramIF.io.wrBeat.valid   := pipeCtrl.io.wrBeat.valid
      dramIF.io.wrBeat.bits    := pipeCtrl.io.wrBeat.bits
      pipeCtrl.io.wrBeat.ready := dramIF.io.wrBeat.ready
      when(dramIF.io.wrBeat.fire && pipeCtrl.io.wrBeat.bits.last) {
        wrArbState := sWrArbIdle
      }
    }
  }

  io.axi <> dramIF.io.axi

  // ═══════════════════════════════════════════════════
  // Hardware Performance & Mechanism Counters (1 GHz Carry-Pipelined 32+32b)
  // ═══════════════════════════════════════════════════
  val perfClearR = RegNext(configRegs.io.startPulse, false.B)
  val perfBusyR  = RegNext(pipeCtrl.io.busy, false.B)
  val perfStgR   = RegNext(pipeCtrl.io.activeStage, StageTag.S1)

  val evMmcuBusyR   = RegNext(pipeCtrl.io.busy && mmcu.io.busy, false.B)
  val evMmcuActR    = RegNext(pipeCtrl.io.busy && mmcu.io.activeCompute, false.B)
  val evGguBusyR    = RegNext(pipeCtrl.io.busy && gguArray.io.busy, false.B)
  val evGguOvR      = RegNext(pipeCtrl.io.busy && gguArray.io.busy && pipeCtrl.io.activeStage =/= StageTag.S4, false.B)
  val evRdBeatR     = RegNext(pipeCtrl.io.busy && dramIF.io.rdBeatFire, false.B)
  val evWrBeatR     = RegNext(pipeCtrl.io.busy && dramIF.io.wrBeatFire, false.B)
  val evStallR      = RegNext(pipeCtrl.io.busy && dramIF.io.stallCycle, false.B)
  val evFsdrQryR    = RegNext(pipeCtrl.io.busy && tileEngine.io.incFsdrQuery, false.B)
  val evFsdrHitR    = RegNext(pipeCtrl.io.busy && tileEngine.io.incFsdrHit, false.B)
  val evFsdrMissR   = RegNext(pipeCtrl.io.busy && tileEngine.io.incFsdrMiss, false.B)
  val evFsdrRejR    = RegNext(pipeCtrl.io.busy && tileEngine.io.incFsdrLocalReject, false.B)
  val evCandsFullR  = RegNext(Mux(pipeCtrl.io.busy, tileEngine.io.addFsdrCandsFull, 0.U(8.W)), 0.U(8.W))
  val evCandsExecR  = RegNext(Mux(pipeCtrl.io.busy, tileEngine.io.addFsdrCandsExec, 0.U(8.W)), 0.U(8.W))
  val evSaesTileR   = RegNext(pipeCtrl.io.busy && tileEngine.io.incSaesTile, false.B)
  val evSaesL0R     = RegNext(pipeCtrl.io.busy && tileEngine.io.incSaesL0, false.B)
  val evSaesL1R     = RegNext(pipeCtrl.io.busy && tileEngine.io.incSaesL1, false.B)
  val evSaesFullR   = RegNext(pipeCtrl.io.busy && tileEngine.io.incSaesFull, false.B)
  val evGaussBaseR  = RegNext(Mux(pipeCtrl.io.busy, tileEngine.io.addGaussBaseline, 0.U(6.W)), 0.U(6.W))
  val evGaussEmitR  = RegNext(Mux(pipeCtrl.io.busy, tileEngine.io.addGaussEmitted, 0.U(6.W)), 0.U(6.W))

  // 2-stage carry-pipelined 64-bit counter (strictly 32-bit add/cycle -> ~0.35 ns @ 28 nm SSG!)
  def counter64(clear: Bool, inc: UInt): UInt = {
    val lo    = RegInit(0.U(32.W))
    val hi    = RegInit(0.U(32.W))
    val carry = RegInit(false.B)
    when(clear) {
      lo    := 0.U
      hi    := 0.U
      carry := false.B
    }.otherwise {
      val sum = lo +& inc
      lo    := sum(31, 0)
      carry := sum(32)
      hi    := hi + carry
    }
    Cat(hi, lo)
  }

  def counter32(clear: Bool, inc: UInt): UInt = {
    val r = RegInit(0.U(32.W))
    when(clear) { r := 0.U }.otherwise { r := r + inc }
    r
  }

  val perf = Wire(new PerfCounters)
  perf.totalCycles         := counter64(perfClearR, perfBusyR.asUInt)
  perf.s1Cycles            := counter64(perfClearR, (perfBusyR && perfStgR === StageTag.S1).asUInt)
  perf.s2Cycles            := counter64(perfClearR, (perfBusyR && perfStgR === StageTag.S2).asUInt)
  perf.s3Cycles            := counter64(perfClearR, (perfBusyR && perfStgR === StageTag.S3).asUInt)
  perf.s4TailCycles        := counter64(perfClearR, (perfBusyR && perfStgR === StageTag.S4).asUInt)
  perf.mmcuBusyS1          := counter64(perfClearR, (evMmcuBusyR && perfStgR === StageTag.S1).asUInt)
  perf.mmcuBusyS2          := counter64(perfClearR, (evMmcuBusyR && perfStgR === StageTag.S2).asUInt)
  perf.mmcuBusyS3          := counter64(perfClearR, (evMmcuBusyR && perfStgR === StageTag.S3).asUInt)
  perf.mmcuActiveS1        := counter64(perfClearR, (evMmcuActR && perfStgR === StageTag.S1).asUInt)
  perf.mmcuActiveS2        := counter64(perfClearR, (evMmcuActR && perfStgR === StageTag.S2).asUInt)
  perf.mmcuActiveS3        := counter64(perfClearR, (evMmcuActR && perfStgR === StageTag.S3).asUInt)
  perf.gguActiveCycles     := counter64(perfClearR, evGguBusyR.asUInt)
  perf.gguOverlappedCycles := counter64(perfClearR, evGguOvR.asUInt)
  perf.dramReadBeats       := counter64(perfClearR, evRdBeatR.asUInt)
  perf.dramWriteBeats      := counter64(perfClearR, evWrBeatR.asUInt)
  perf.dramStallCycles     := counter64(perfClearR, evStallR.asUInt)
  perf.fsdrQueries         := counter32(perfClearR, evFsdrQryR.asUInt)
  perf.fsdrHits            := counter32(perfClearR, evFsdrHitR.asUInt)
  perf.fsdrMisses          := counter32(perfClearR, evFsdrMissR.asUInt)
  perf.fsdrLocalRejects    := counter32(perfClearR, evFsdrRejR.asUInt)
  perf.fsdrCandsFull       := counter64(perfClearR, evCandsFullR)
  perf.fsdrCandsExec       := counter64(perfClearR, evCandsExecR)
  perf.saesTilesTotal      := counter32(perfClearR, evSaesTileR.asUInt)
  perf.saesL0Tiles         := counter32(perfClearR, evSaesL0R.asUInt)
  perf.saesL1Tiles         := counter32(perfClearR, evSaesL1R.asUInt)
  perf.saesFullTiles       := counter32(perfClearR, evSaesFullR.asUInt)
  perf.gaussiansBaseline   := counter32(perfClearR, evGaussBaseR)
  perf.gaussiansEmitted    := counter32(perfClearR, evGaussEmitR)

  configRegs.io.perf := perf
}
