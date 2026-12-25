package scarf.control

import chisel3._
import chisel3.util._
import scarf._
import scarf.fsdr.FSDRSubsystem
import scarf.saes.{SAESClassifier, SAESAggregator}
import scarf.ggu.GGUJobHeader
import scarf.memory.{DRAMReadCmd, DRAMReadData}

/**
  * TileEngine — Fused S2-S3-S4 Probe-First Tile Pipeline Engine.
  *
  * 28 nm FF/SRAM balanced architecture:
  *   - All bulk tables (`tileFeatMem` 4 KB, `probeBankMem` 4x256 B, `costScoreMem`
  *     256 B, `depthCandMem` 256 B) reside in SyncReadMem SRAMs (0 bulk FFs!).
  *   - Writes retained Gaussian descriptors straight into GGUArray's SyncReadMem
  *     ring buffer and enqueues an 80-bit GGUJobHeader for full S4 overlap!
  *   - Packs active tile pixels into 48-row MMCU compaction counters for high
  *     utilization on the shared 48x48 MMCU with linear SAES compute savings.
  */
object TileState extends ChiselEnum {
  val sIdle, sLoadCandCmd, sLoadCandData, sCandUnpack, sLoadTileCmd, sLoadTileData,
      sSAES_L0_Pre1, sSAES_L0_Pre2, sSAES_L0_Pre3, sSAES_L0, sLoadCurPix, sFSDRQuery,
      sFSDRWindow0, sFSDRWindow1, sFSDRWindow2, sFSDRWindow3, sFSDRWindow4,
      sCVAddr0, sCVAddr1, sCVReadCmd, sCVReadData, sCVDotFlush, sSoftmaxFeed, sSoftmaxWait, sSAES_L1,
      sS2MMCU, sS3Aggregate, sS3MMCU, sWriteGGUDesc, sEnqueueGGU, sNextTile, sDone = Value
}

class TileEngine(p: ScarfParams) extends Module {
  val io = IO(new Bundle {
    val start         = Input(Bool())
    val numTiles      = Input(UInt(16.W))
    val featureDim    = Input(UInt(10.W))
    val numDepthCands = Input(UInt(8.W))
    val featGridW     = Input(UInt(10.W))
    val tgtGridW      = Input(UInt(10.W))
    val config        = Input(new RuntimeConfig(p))

    val busy          = Output(Bool())
    val done          = Output(Bool())
    val activeStage   = Output(UInt(2.W))

    // Shared DRAM Read Port
    val rdCmd         = Decoupled(new DRAMReadCmd(p))
    val rdData        = Flipped(Decoupled(new DRAMReadData(p)))

    // Shared MMCU Launch Port
    val mmcuStart     = Output(Bool())
    val mmcuStage     = Output(UInt(2.W))
    val mmcuMode      = Output(MMCUMode())
    val mmcuAct       = Output(ActType())
    val mmcuM         = Output(UInt(16.W))
    val mmcuK         = Output(UInt(16.W))
    val mmcuN         = Output(UInt(16.W))
    val mmcuDone      = Input(Bool())

    // Shared BilinearUnit Port
    val bilEnable     = Output(Bool())
    val bilCoordX     = Output(SInt(16.W))
    val bilCoordY     = Output(SInt(16.W))
    val bilTaps00     = Output(Vec(p.bilinearChannels, SInt(p.dataWidth.W)))
    val bilTaps01     = Output(Vec(p.bilinearChannels, SInt(p.dataWidth.W)))
    val bilTaps10     = Output(Vec(p.bilinearChannels, SInt(p.dataWidth.W)))
    val bilTaps11     = Output(Vec(p.bilinearChannels, SInt(p.dataWidth.W)))
    val bilValid      = Input(Bool())
    val bilResults    = Input(Vec(p.bilinearChannels, SInt(p.dataWidth.W)))

    // Shared VectorALU Softmax Port
    val smStart       = Output(Bool())
    val smNumCands    = Output(UInt(8.W))
    val smInValid     = Output(Bool())
    val smLogitIn     = Output(SInt(p.dataWidth.W))
    val smDepthCandIn = Output(UInt(p.depthWidth.W))
    val smPass        = Input(UInt(2.W))
    val smDone        = Input(Bool())
    val smDepthOut    = Input(UInt(p.depthWidth.W))

    // GGU SRAM Descriptor Write + Lightweight Header Enqueue
    val gguDescWrEn   = Output(Bool())
    val gguDescWrSlot = Output(UInt(6.W))
    val gguDescWrData = Output(new RawGaussianDesc(p))
    val gguJobOut     = Decoupled(new GGUJobHeader(p))

    // Mechanism counters
    val incFsdrQuery       = Output(Bool())
    val incFsdrHit         = Output(Bool())
    val incFsdrMiss        = Output(Bool())
    val incFsdrLocalReject = Output(Bool())
    val addFsdrCandsFull   = Output(UInt(8.W))
    val addFsdrCandsExec   = Output(UInt(8.W))
    val incSaesTile        = Output(Bool())
    val incSaesL0          = Output(Bool())
    val incSaesL1          = Output(Bool())
    val incSaesFull        = Output(Bool())
    val addGaussBaseline   = Output(UInt(6.W))
    val addGaussEmitted    = Output(UInt(6.W))
  })

  val fsdr    = Module(new FSDRSubsystem(p))
  val saesCls = Module(new SAESClassifier(p))
  val saesAgg = Module(new SAESAggregator(p))

  // Probe-first ordering in a 4x4 tile: 4 corners, 4 edge midpoints, 8 remaining
  private val probeOrder = VecInit(Seq(0, 3, 12, 15, 1, 7, 8, 14, 2, 4, 5, 6, 9, 10, 11, 13).map(_.U(4.W)))
  private val cornerIdx  = VecInit(Seq(0, 3, 12, 15).map(_.U(4.W)))

  // ── SRAM-backed Tile Tables (ZERO bulk FF bloat!) ──
  val tileFeatMem  = SyncReadMem(128, UInt(p.axiDataWidth.W))             // 4 KB: 16 pix x 8 beats
  val probeBankMem = Seq.fill(4)(SyncReadMem(8, UInt(p.axiDataWidth.W)))  // 4 x 256 B: parallel corner probes
  val depthCandMem = SyncReadMem(128, UInt(p.depthWidth.W))               // 256 B: global depth table
  val costScoreMem = SyncReadMem(128, SInt(p.dataWidth.W))                // 256 B: active pixel cost volume

  // Minimal FFs: 16 regressed depths (256b), 1 active pixel feature organized as
  // 8 aligned beats x 16 elements (avoids 128-way dynamic mux bloat!), 4 probe summary attrs
  val tileDepths     = RegInit(VecInit(Seq.fill(16)(FixedPoint.Q8_8_ONE.U(p.depthWidth.W))))
  val curPixBeats    = Reg(Vec(8, UInt(p.axiDataWidth.W)))
  val curPixFeat     = Wire(Vec(p.lshFeatureDim, SInt(p.dataWidth.W)))
  for (b <- 0 until 8; e <- 0 until p.elemsPerBeat) {
    val idx = b * p.elemsPerBeat + e
    if (idx < p.lshFeatureDim) {
      curPixFeat(idx) := curPixBeats(b)((e + 1) * 16 - 1, e * 16).asSInt
    }
  }
  val probeLeadAttr  = Reg(Vec(4, Vec(4, SInt(p.dataWidth.W)))) // 4 probes x first 4 Q4.12 channels (scale/opac)
  val minDepthReg    = RegInit(FixedPoint.Q8_8_ONE.U(p.depthWidth.W))
  val maxDepthReg    = RegInit((FixedPoint.Q8_8_ONE * 10).U(p.depthWidth.W))

  import TileState._
  val state = RegInit(sIdle)

  val totalTilesReg  = RegInit(1.U(16.W))
  val featDimReg     = RegInit(128.U(10.W))
  val numDepthReg    = RegInit(64.U(8.W))
  val featGridWReg   = RegInit(64.U(10.W))
  val tgtGridWReg    = RegInit(64.U(10.W))
  val tileIdx        = RegInit(0.U(16.W))
  val tileRowReg     = RegInit(0.U(10.W))
  val tileColReg     = RegInit(0.U(10.W))
  val gaussOutCursor = RegInit(0.U(32.W))
  val gguSlotBase    = RegInit(0.U(6.W))
  val gguDescIdx     = RegInit(0.U(5.W))

  // 4-stage pipelined estCenterIdx registers (strict <= 1 simple op/cycle for 1 GHz!)
  val anchorClampedReg = RegInit(0.U(16.W))
  val anchorProdReg    = RegInit(0.U(24.W))
  val recipValReg      = RegInit(32768.U(16.W))
  val recipShiftReg    = RegInit(15.U(6.W))
  val prodFullReg      = RegInit(0.U(40.W))
  val halfRoundReg     = RegInit(0.U(40.W))
  val prodSumReg       = RegInit(0.U(41.W))
  val estCenterIdxReg  = RegInit(0.U(8.W))
  val depthSpanReg     = RegInit((FixedPoint.Q8_8_ONE * 9).U(p.depthWidth.W))

  // Incremental tile, pixel, & candidate addresses (pure FF -> output port!)
  val tileBaseAddrReg = RegInit(0.U(32.W))
  val curGlobalPixX   = RegInit(0.U(12.W))
  val curGlobalPixY   = RegInit(0.U(12.W))
  val curRowPixBase   = RegInit(0.U(22.W))
  val curRowAddrBase  = RegInit(0.U(32.W))
  val tgtXReg         = RegInit(0.U(12.W))
  val cvAddrReg       = RegInit(0.U(32.W))
  val curRefBeatReg   = RegInit(0.U(p.axiDataWidth.W))
  val tileBytesReg    = RegInit(0.U(32.W))
  val beatsPerGReg    = RegInit(3.U(4.W))
  val saesRdStep      = RegInit(0.U(5.W))

  // 4-stage pipelined dot-product regs (16x16 mult -> 8 pairs -> 4 quads -> 40b acc!)
  val dotPipeVld     = RegInit(false.B)
  val dotPipeProds   = Reg(Vec(p.elemsPerBeat, SInt(32.W)))
  val dotPairVld     = RegInit(false.B)
  val dotPairSums    = Reg(Vec(8, SInt(33.W)))
  val dotQuadVld     = RegInit(false.B)
  val dotQuadSums    = Reg(Vec(4, SInt(34.W)))

  val candBeatCnt    = RegInit(0.U(5.W))
  val candBeatBuf    = Reg(UInt(p.axiDataWidth.W))
  val candUnpackSub  = RegInit(0.U(4.W))
  val candIsLastBeat = RegInit(false.B)

  val tileBeatCnt    = RegInit(0.U(8.W))
  val loadPixBeat    = RegInit(0.U(4.W))

  val tileLevel      = RegInit(SAESLevel.sFull)
  val l1Checked      = RegInit(false.B)
  val pixStep        = RegInit(0.U(5.W))
  val pixQueueLen    = RegInit(16.U(5.W))
  val curPixIdx      = probeOrder(pixStep(3, 0))

  val candStart      = RegInit(0.U(8.W))
  val candExec       = RegInit(64.U(8.W))
  val candCursor     = RegInit(0.U(8.W))
  val cvBeatCnt      = RegInit(0.U(4.W))
  val cvNextBeat     = RegInit(1.U(3.W))
  val dotAcc         = RegInit(0.S(40.W))
  val smFeedIdx      = RegInit(0.U(8.W))
  val smPrefetchVld  = RegInit(false.B)
  val smPrefetchVld2 = RegInit(false.B)
  val smLastSent     = RegInit(false.B)
  val smLastSent2    = RegInit(false.B)

  // 48-row MMCU compaction counters
  val s2CompactedPix = RegInit(0.U(10.W))
  val s3CompactedPix = RegInit(0.U(10.W))
  val mmcuIssued     = RegInit(false.B)

  val curFeatVar     = RegInit(0.U(32.W))
  val curDepthMean   = RegInit(0.U(p.depthWidth.W))
  val curDepthVar    = RegInit(0.U(32.W))
  val aggScales      = Reg(Vec(4, SInt(p.dataWidth.W)))
  val aggOpacities   = Reg(Vec(4, SInt(p.dataWidth.W)))

  val featBytes      = (featDimReg << 1)
  val featBeats      = (featDimReg >> 4)(4, 0)
  val candBeats      = ((numDepthReg +& 15.U) >> 4)(4, 0)
  val tileTotalBeats = (featBeats << 4)(7, 0)
  val tilesPerRow    = Mux(featGridWReg >= 4.U, featGridWReg >> 2, 1.U)

  // Defaults
  io.busy        := state =/= sIdle
  io.done        := state === sDone
  io.activeStage := Mux(
    state === sSAES_L0 || state === sSAES_L1 || state === sS3Aggregate ||
      state === sS3MMCU || state === sWriteGGUDesc || state === sEnqueueGGU,
    StageTag.S3,
    StageTag.S2,
  )

  io.rdCmd.valid         := false.B
  io.rdCmd.bits.addr     := 0.U
  io.rdCmd.bits.burstLen := 0.U
  io.rdData.ready        := false.B

  io.mmcuStart := false.B
  io.mmcuStage := StageTag.S2
  io.mmcuMode  := MMCUMode.mConv
  io.mmcuAct   := ActType.aReLU
  io.mmcuM     := 0.U
  io.mmcuK     := 0.U
  io.mmcuN     := 0.U

  io.bilEnable := false.B
  io.bilCoordX := 0.S
  io.bilCoordY := 0.S
  for (i <- 0 until p.bilinearChannels) {
    io.bilTaps00(i) := 0.S
    io.bilTaps01(i) := 0.S
    io.bilTaps10(i) := 0.S
    io.bilTaps11(i) := 0.S
  }

  io.smStart       := false.B
  io.smNumCands    := candExec
  io.smInValid     := false.B
  io.smLogitIn     := 0.S
  io.smDepthCandIn := 0.U

  io.gguDescWrEn   := false.B
  io.gguDescWrSlot := 0.U
  io.gguDescWrData := DontCare
  io.gguJobOut.valid := false.B
  io.gguJobOut.bits  := DontCare

  io.incFsdrQuery       := false.B
  io.incFsdrHit         := false.B
  io.incFsdrMiss        := false.B
  io.incFsdrLocalReject := false.B
  io.addFsdrCandsFull   := 0.U
  io.addFsdrCandsExec   := 0.U
  io.incSaesTile        := false.B
  io.incSaesL0          := false.B
  io.incSaesL1          := false.B
  io.incSaesFull        := false.B
  io.addGaussBaseline   := 0.U
  io.addGaussEmitted    := 0.U

  // ── FSDR Subsystem wiring ──
  fsdr.io.frameFlush    := state === sIdle && io.start
  fsdr.io.tileReset     := state === sLoadTileCmd && tileBeatCnt === 0.U
  fsdr.io.fsdrEnabled   := io.config.fsdrEnabled
  fsdr.io.hammingThresh := io.config.fsdrHammingThresh
  fsdr.io.contractShift := io.config.fsdrContractShift
  fsdr.io.gammaQ10      := io.config.fsdrDepthGammaQ10
  fsdr.io.numDepthCands := numDepthReg
  fsdr.io.queryStart    := false.B
  fsdr.io.featureIn     := curPixFeat
  val fsdrUpdateSigReg = RegNext(fsdr.io.querySig, 0.U(p.lshDim.W))
  fsdr.io.updateValid   := false.B
  fsdr.io.updateSig     := fsdrUpdateSigReg
  fsdr.io.updateDepth   := io.smDepthOut

  // ── SAES Classifier wiring (reads 4 corner probe SRAM banks in parallel!) ──
  saesCls.io.saesEnabled    := io.config.saesEnabled
  saesCls.io.featureDim     := featDimReg
  saesCls.io.featVarThresh  := io.config.saesFeatVarThresh
  saesCls.io.depthVarThresh := io.config.saesDepthVarThresh
  saesCls.io.startL0        := false.B
  saesCls.io.startL1        := false.B

  // 3-cycle pipelined probe SRAM read (SRAM -> word FF -> 8-lane half FF -> SAESClassifier)
  // Completely eliminates both SRAM Q-pin delay and 2:1 half-beat mux before SAESClassifier!
  val probeRdActive   = state === sSAES_L0_Pre1 || state === sSAES_L0_Pre2 || state === sSAES_L0_Pre3 || state === sSAES_L0
  val probeRdBeat     = saesRdStep(3, 1)
  val probeRdWords    = (0 until 4).map(c => probeBankMem(c).read(probeRdBeat, probeRdActive))
  val probeRdWordsReg = probeRdWords.map(w => RegNext(w, 0.U(p.axiDataWidth.W)))
  val saesHalfSelD1   = RegNext(saesRdStep(0), false.B)
  val saesHalfSelD2   = RegNext(saesHalfSelD1, false.B)
  val probeHalfReg    = Reg(Vec(4, Vec(saesCls.simdLanes, SInt(p.dataWidth.W))))

  when(probeRdActive) {
    saesRdStep := saesRdStep + 1.U
  }
  for (c <- 0 until 4; lane <- 0 until saesCls.simdLanes) {
    val loElem = probeRdWordsReg(c)((lane + 1) * 16 - 1, lane * 16).asSInt
    val hiElem = probeRdWordsReg(c)((lane + 9) * 16 - 1, (lane + 8) * 16).asSInt
    probeHalfReg(c)(lane)          := Mux(saesHalfSelD2, hiElem, loElem)
    saesCls.io.probeFeats(c)(lane) := probeHalfReg(c)(lane)
  }
  for (c <- 0 until 4) {
    saesCls.io.probeDepths(c) := tileDepths(cornerIdx(c))
  }

  // ── SAES Aggregator wiring (2-stage registered probeFeatDistSq — ZERO comb mult into SAESAgg!) ──
  val probeDiffLeadReg   = Reg(Vec(4, SInt(17.W)))
  val probeFeatDistSqReg = Reg(Vec(4, UInt(16.W)))
  for (c <- 0 until 4) {
    probeDiffLeadReg(c)   := probeLeadAttr(c)(0) -& probeLeadAttr(0)(0)
    probeFeatDistSqReg(c) := ((probeDiffLeadReg(c) * probeDiffLeadReg(c)).asUInt >> 16)(15, 0)
  }

  saesAgg.io.start          := false.B
  saesAgg.io.level          := tileLevel
  saesAgg.io.numNonProbes   := Mux(tileLevel === SAESLevel.sL0, 12.U, 16.U - io.config.saesL1Anchors)
  saesAgg.io.featVarQ8_24   := curFeatVar
  saesAgg.io.depthMeanQ8_8  := curDepthMean
  saesAgg.io.depthVarQ16_16 := curDepthVar
  saesAgg.io.invBetaXSqQ8   := io.config.saesInvBetaXSqQ8
  saesAgg.io.invBetaFSqQ8   := io.config.saesInvBetaFSqQ8
  saesAgg.io.invBetaDQ8     := io.config.saesInvBetaDQ8
  for (c <- 0 until 4) {
    saesAgg.io.probeDepths(c)    := tileDepths(cornerIdx(c))
    saesAgg.io.probeScales(c)    := probeLeadAttr(c)(0)
    saesAgg.io.probeOpacities(c) := probeLeadAttr(c)(1)
    saesAgg.io.featDistSq(c)     := probeFeatDistSqReg(c)
  }

  // Tile SRAM read for curPixFeat (8 beats -> 128 Q4.12 elements)
  val tileMemRdEn   = state === sLoadCurPix && loadPixBeat < featBeats
  val tileMemRdAddr = ((curPixIdx << 3) + loadPixBeat)(6, 0)
  val tileMemRdData = tileFeatMem.read(tileMemRdAddr, tileMemRdEn)
  val tileMemRdVld  = RegNext(tileMemRdEn, false.B)
  val tileMemRdBeat = RegNext(loadPixBeat, 0.U(4.W))

  when(tileMemRdVld) {
    curPixBeats(tileMemRdBeat(2, 0)) := tileMemRdData
  }

  // Cost score & depth candidate SRAM read ports for 2-pass Softmax feed (registered output FFs
  // isolate 28 nm SRAM Q-pin from VectorALU ExpLUT/compare for clean 1 GHz top-level timing!)
  val smRdEn     = state === sSoftmaxFeed && (io.smPass === 1.U || io.smPass === 2.U) && !smLastSent
  val smScoreRd  = costScoreMem.read(smFeedIdx(6, 0), smRdEn)
  val smCandRd   = depthCandMem.read((candStart + smFeedIdx)(6, 0), smRdEn)
  val smScoreReg = RegNext(smScoreRd, 0.S(p.dataWidth.W))
  val smCandReg  = RegNext(smCandRd, 0.U(p.depthWidth.W))
  io.smInValid     := smPrefetchVld2
  io.smLogitIn     := smScoreReg
  io.smDepthCandIn := smCandReg

  // Monotonic nearest depth index estimation via registered depthSpan -> RecipApprox
  depthSpanReg := Mux(maxDepthReg > minDepthReg, maxDepthReg - minDepthReg, 1.U)
  val recipSpan = Module(new RecipApprox(16))
  recipSpan.io.denom := depthSpanReg
  val anchorClamped = Mux(
    fsdr.io.anchorDepth <= minDepthReg,
    0.U,
    Mux(fsdr.io.anchorDepth >= maxDepthReg, depthSpanReg, fsdr.io.anchorDepth - minDepthReg),
  )

  val tileRow    = tileRowReg
  val tileCol    = tileColReg
  val pixInTileY = curPixIdx >> 2
  val pixInTileX = curPixIdx(1, 0)
  val globalPixX = (tileCol << 2) + pixInTileX
  val globalPixY = (tileRow << 2) + pixInTileY

  // Stage-2a/2b/2c strict depth-1 unconditional balanced binary adder tree + 40-bit accumulate (1 GHz clean!)
  dotPairVld := dotPipeVld
  for (k <- 0 until 8) {
    dotPairSums(k) := dotPipeProds(k * 2) +& dotPipeProds(k * 2 + 1)
  }
  dotQuadVld := dotPairVld
  for (q <- 0 until 4) {
    dotQuadSums(q) := dotPairSums(q * 2) +& dotPairSums(q * 2 + 1)
  }
  when(dotQuadVld) {
    val q01 = dotQuadSums(0) +& dotQuadSums(1)
    val q23 = dotQuadSums(2) +& dotQuadSums(3)
    dotAcc := dotAcc + (q01 +& q23)
  }

  switch(state) {
    is(sIdle) {
      when(io.start) {
        totalTilesReg  := Mux(io.numTiles === 0.U, 1.U, io.numTiles)
        featDimReg     := Mux(io.featureDim === 0.U, 128.U, io.featureDim)
        numDepthReg    := Mux(io.numDepthCands === 0.U, 64.U, io.numDepthCands)
        featGridWReg   := Mux(io.featGridW === 0.U, 64.U, io.featGridW)
        tgtGridWReg    := Mux(io.tgtGridW === 0.U, Mux(io.featGridW === 0.U, 64.U, io.featGridW), io.tgtGridW)
        tileIdx         := 0.U
        tileRowReg      := 0.U
        tileColReg      := 0.U
        tileBaseAddrReg := io.config.tileFeatBaseAddr
        beatsPerGReg    := Mux(io.config.shDegree <= 2.U, 3.U, Mux(io.config.shDegree === 3.U, 5.U, 6.U))
        dotPipeVld      := false.B
        dotPairVld      := false.B
        dotQuadVld      := false.B
        gaussOutCursor  := io.config.gaussianOutBaseAddr
        gguSlotBase    := 0.U
        candBeatCnt    := 0.U
        s2CompactedPix := 0.U
        s3CompactedPix := 0.U
        state          := sLoadCandCmd
      }
    }

    // 1. Load global depth candidates D into depthCandMem SRAM (1 beat -> 16 entries)
    is(sLoadCandCmd) {
      io.rdCmd.valid         := true.B
      io.rdCmd.bits.addr     := io.config.depthCandBaseAddr + (candBeatCnt.pad(32) << 5)
      io.rdCmd.bits.burstLen := 0.U // 1 beat at a time while unpacking 16 entries into SRAM
      when(io.rdCmd.fire) {
        state := sLoadCandData
      }
    }

    is(sLoadCandData) {
      io.rdData.ready := true.B
      when(io.rdData.fire) {
        candBeatBuf    := io.rdData.bits.data
        candUnpackSub  := 0.U
        candIsLastBeat := (candBeatCnt + 1.U >= candBeats)
        state          := sCandUnpack
      }
    }

    is(sCandUnpack) {
      val absIdx = (candBeatCnt << 4) + candUnpackSub
      val elem   = (candBeatBuf >> (candUnpackSub << 4))(15, 0)
      when(absIdx < 128.U) {
        depthCandMem.write(absIdx(6, 0), elem)
        when(absIdx === 0.U) { minDepthReg := elem }
        when(absIdx === numDepthReg - 1.U) { maxDepthReg := elem }
      }
      when(candUnpackSub === 15.U) {
        candBeatCnt := candBeatCnt + 1.U
        when(candIsLastBeat) {
          tileBeatCnt := 0.U
          state       := sLoadTileCmd
        }.otherwise {
          state := sLoadCandCmd
        }
      }.otherwise {
        candUnpackSub := candUnpackSub + 1.U
      }
    }

    // 2. Burst-load contiguous tile-aligned S1 features (4 KB = 2 x 64-beat bursts)
    is(sLoadTileCmd) {
      val remaining    = tileTotalBeats - tileBeatCnt
      val thisBurst    = Mux(remaining > 64.U, 64.U, remaining)
      io.rdCmd.valid         := true.B
      io.rdCmd.bits.addr     := tileBaseAddrReg + (tileBeatCnt.pad(32) << 5)
      io.rdCmd.bits.burstLen := Mux(thisBurst > 0.U, thisBurst - 1.U, 0.U)
      when(io.rdCmd.fire) {
        state := sLoadTileData
      }
    }

    is(sLoadTileData) {
      io.rdData.ready := true.B
      when(io.rdData.fire) {
        tileFeatMem.write(tileBeatCnt(6, 0), io.rdData.bits.data)
        val pixOfBeat = tileBeatCnt(6, 3)
        val beatInPix = tileBeatCnt(2, 0)
        for (c <- 0 until 4) {
          when(pixOfBeat === cornerIdx(c)) {
            probeBankMem(c).write(beatInPix, io.rdData.bits.data)
            when(beatInPix === 0.U) {
              for (a <- 0 until 4) {
                probeLeadAttr(c)(a) := io.rdData.bits.data((a + 1) * 16 - 1, a * 16).asSInt
              }
            }
          }
        }
        val nextBeat = tileBeatCnt + 1.U
        tileBeatCnt := nextBeat
        when(io.rdData.bits.last) {
          when(nextBeat >= tileTotalBeats) {
            tileLevel  := SAESLevel.sFull
            l1Checked  := false.B
            pixStep    := 0.U
            saesRdStep := 0.U
            state      := sSAES_L0_Pre1
          }.otherwise {
            state := sLoadTileCmd
          }
        }
      }
    }

    // 2b. 3-cycle pipelined prefetch of probe beat 0 (SRAM -> word FF -> 8-lane half FF) before SAES L0
    is(sSAES_L0_Pre1) {
      state := sSAES_L0_Pre2
    }

    is(sSAES_L0_Pre2) {
      state := sSAES_L0_Pre3
    }

    is(sSAES_L0_Pre3) {
      saesCls.io.startL0 := true.B
      state              := sSAES_L0
    }

    // 3. Hardware SAES L0 Feature-Consistency Check
    is(sSAES_L0) {
      when(saesCls.io.l0Done) {
        curFeatVar := saesCls.io.featVarOut
        when(io.config.saesEnabled && saesCls.io.l0Hit) {
          tileLevel      := SAESLevel.sL0
          l1Checked      := true.B
          pixQueueLen    := Mux(io.config.saesL0Anchors === 0.U, 4.U, io.config.saesL0Anchors)
          io.incSaesTile := true.B
          io.incSaesL0   := true.B
        }.otherwise {
          tileLevel   := SAESLevel.sFull
          l1Checked   := !io.config.saesEnabled
          pixQueueLen := Mux(io.config.saesEnabled, 4.U, 16.U)
          when(!io.config.saesEnabled) {
            io.incSaesTile := true.B
            io.incSaesFull := true.B
          }
        }
        loadPixBeat := 0.U
        state       := sLoadCurPix
      }
    }

    // 4. Load active pixel 128-D feature from tileFeatMem SRAM (8 cycles)
    // Precompute pipelined pixel coords & row base byte address during beats 0..2 (ZERO cycle overhead!)
    is(sLoadCurPix) {
      when(loadPixBeat === 0.U) {
        curGlobalPixX := globalPixX
        curGlobalPixY := globalPixY
      }.elsewhen(loadPixBeat === 1.U) {
        curRowPixBase := curGlobalPixY * tgtGridWReg
      }.elsewhen(loadPixBeat === 2.U) {
        curRowAddrBase := io.config.tgtFeatBaseAddr + (curRowPixBase.pad(32) * featBytes.pad(32))
      }
      when(loadPixBeat < featBeats) {
        loadPixBeat := loadPixBeat + 1.U
      }.otherwise {
        fsdr.io.queryStart := true.B
        state              := sFSDRQuery
      }
    }

    // 5. FSDR Semantic Lookup (Stage 0 of 4-cycle pipelined window centering)
    is(sFSDRQuery) {
      when(fsdr.io.queryDone) {
        io.incFsdrQuery       := true.B
        io.incFsdrHit         := fsdr.io.useNarrow
        io.incFsdrMiss        := !fsdr.io.useNarrow
        io.incFsdrLocalReject := fsdr.io.localRejected
        io.addFsdrCandsFull   := numDepthReg
        io.addFsdrCandsExec   := fsdr.io.execCandidates

        candExec   := fsdr.io.execCandidates
        candCursor := 0.U
        when(fsdr.io.useNarrow) {
          anchorClampedReg := anchorClamped
          recipValReg      := recipSpan.io.recipVal
          recipShiftReg    := recipSpan.io.shiftAmt
          state            := sFSDRWindow0
        }.otherwise {
          candStart := 0.U
          state     := sCVAddr0
        }
      }
    }

    // 5a. Stage 1: pure reg * reg -> anchorProdReg (16x8 mult)
    is(sFSDRWindow0) {
      anchorProdReg := (anchorClampedReg * (numDepthReg - 1.U))(23, 0)
      state         := sFSDRWindow1
    }

    // 5b. Stage 2: 24x16 multiply + rounding offset
    is(sFSDRWindow1) {
      prodFullReg  := anchorProdReg * recipValReg
      halfRoundReg := Mux(recipShiftReg > 0.U, 1.U(40.W) << (recipShiftReg - 1.U), 0.U(40.W))
      state        := sFSDRWindow2
    }

    // 5c. Stage 3: 40-bit rounding add
    is(sFSDRWindow2) {
      prodSumReg := prodFullReg +& halfRoundReg
      state      := sFSDRWindow3
    }

    // 5d. Stage 4: variable right-shift -> estCenterIdxReg
    is(sFSDRWindow3) {
      estCenterIdxReg := (prodSumReg >> recipShiftReg)(7, 0)
      state           := sFSDRWindow4
    }

    // 5e. Stage 5: clamp candStart cleanly from registered estCenterIdxReg
    is(sFSDRWindow4) {
      val halfW    = candExec >> 1
      val rawStart = Mux(estCenterIdxReg > halfW, estCenterIdxReg - halfW, 0.U)
      val maxStart = numDepthReg - candExec
      candStart   := Mux(rawStart > maxStart, maxStart, rawStart)
      state       := sCVAddr0
    }

    // 6a-0. Compute wrapped horizontal target coordinate into FF
    is(sCVAddr0) {
      val absCand = candStart + candCursor
      tgtXReg       := Mux(curGlobalPixX >= absCand, curGlobalPixX - absCand, curGlobalPixX + tgtGridWReg - absCand)
      curRefBeatReg := curPixBeats(0)
      state         := sCVAddr1
    }

    // 6a-1. Compute target byte address from registered tgtXReg (ZERO comb path to io.rdCmd!)
    is(sCVAddr1) {
      cvAddrReg := curRowAddrBase + (tgtXReg.pad(22) * featBytes.pad(22)).pad(32)
      state     := sCVReadCmd
    }

    // 6b. Alias-Free Horizontal Epipolar Sampling & 4-Stage Pipelined Cost-Volume Dot-Product
    is(sCVReadCmd) {
      io.rdCmd.valid         := true.B
      io.rdCmd.bits.addr     := cvAddrReg
      io.rdCmd.bits.burstLen := Mux(featBeats > 0.U, featBeats - 1.U, 0.U)
      dotPipeVld             := false.B
      when(io.rdCmd.fire) {
        cvBeatCnt  := 0.U
        cvNextBeat := 1.U
        dotAcc     := 0.S
        state      := sCVReadData
      }
    }

    is(sCVReadData) {
      io.rdData.ready := true.B
      dotPipeVld      := io.rdData.fire
      val prefetchedNextBeat = curPixBeats(cvNextBeat)
      when(io.rdData.fire) {
        io.bilEnable := true.B
        io.bilCoordX := ((candStart + candCursor) << 8).asSInt
        io.bilCoordY := (curGlobalPixY << 8).asSInt
        val refBeatWord = curRefBeatReg
        for (e <- 0 until p.elemsPerBeat) {
          val tgtVal     = io.rdData.bits.data((e + 1) * 16 - 1, e * 16).asSInt
          val refVal     = refBeatWord((e + 1) * 16 - 1, e * 16).asSInt
          val nxt        = (e + 1) % p.elemsPerBeat
          val tgtValNxt  = io.rdData.bits.data((nxt + 1) * 16 - 1, nxt * 16).asSInt
          val refValNxt  = refBeatWord((nxt + 1) * 16 - 1, nxt * 16).asSInt
          io.bilTaps00(e) := tgtVal
          io.bilTaps01(e) := tgtValNxt
          io.bilTaps10(e) := refVal
          io.bilTaps11(e) := refValNxt
          if (e + p.elemsPerBeat < p.bilinearChannels) {
            io.bilTaps00(e + p.elemsPerBeat) := refVal
            io.bilTaps01(e + p.elemsPerBeat) := tgtVal
            io.bilTaps10(e + p.elemsPerBeat) := tgtValNxt
            io.bilTaps11(e + p.elemsPerBeat) := refValNxt
          }
          // Stage 1: pure FF * input -> registered dotPipeProds (ZERO 8:1 mux before mult!)
          dotPipeProds(e) := refVal * tgtVal
        }
        cvBeatCnt     := cvBeatCnt + 1.U
        cvNextBeat    := cvNextBeat + 1.U
        curRefBeatReg := prefetchedNextBeat
        when(io.rdData.bits.last) {
          state := sCVDotFlush
        }
      }
    }

    is(sCVDotFlush) {
      // Wait for Stage-2a/2b/2c strict depth-1 balanced binary adder tree + 40-bit accumulate to finish
      dotPipeVld := false.B
      when(!dotPipeVld && !dotPairVld && !dotQuadVld) {
        // Shift by 17 keeps 128-D LayerNorm dot products around +4.0 Q4.12 (ZERO saturation clipping!)
        val scaledScore = FixedPoint.satSInt(dotAcc >> 17, p.dataWidth)
        costScoreMem.write(candCursor(6, 0), scaledScore)
        when(candCursor + 1.U >= candExec) {
          io.smStart     := true.B
          smFeedIdx      := 0.U
          smPrefetchVld  := false.B
          smPrefetchVld2 := false.B
          smLastSent     := false.B
          smLastSent2    := false.B
          state          := sSoftmaxFeed
        }.otherwise {
          candCursor := candCursor + 1.U
          state      := sCVAddr0
        }
      }
    }

    // 7. 2-Pass VectorALU Softmax + Expected Depth Regression (2-cycle SRAM+FF prefetch)
    is(sSoftmaxFeed) {
      smPrefetchVld2 := smPrefetchVld
      smLastSent2    := smLastSent
      when(smLastSent2) {
        // The last element of pass 2 was just delivered to VectorALU
        smPrefetchVld  := false.B
        smPrefetchVld2 := false.B
        smLastSent     := false.B
        smLastSent2    := false.B
        state          := sSoftmaxWait
      }.elsewhen(smLastSent) {
        smPrefetchVld := false.B
      }.elsewhen(io.smPass === 1.U || io.smPass === 2.U) {
        smPrefetchVld := true.B
        when(smFeedIdx + 1.U >= candExec) {
          smFeedIdx := 0.U
          when(io.smPass === 2.U) {
            smLastSent := true.B
          }
        }.otherwise {
          smFeedIdx := smFeedIdx + 1.U
        }
      }
    }

    is(sSoftmaxWait) {
      when(io.smDone) {
        tileDepths(curPixIdx) := io.smDepthOut
        fsdr.io.updateValid   := true.B

        when(!l1Checked && pixStep === 3.U) {
          saesCls.io.startL1 := true.B
          state              := sSAES_L1
        }.elsewhen(pixStep + 1.U < pixQueueLen) {
          pixStep     := pixStep + 1.U
          loadPixBeat := 0.U
          state       := sLoadCurPix
        }.otherwise {
          val newS2Pix   = s2CompactedPix + pixQueueLen
          s2CompactedPix := newS2Pix
          val isLastTile = (tileIdx + 1.U >= totalTilesReg)
          when(newS2Pix >= p.peArraySize.U || isLastTile) {
            mmcuIssued := false.B
            state      := sS2MMCU
          }.otherwise {
            state := Mux(tileLevel === SAESLevel.sFull, sS3MMCU, sS3Aggregate)
          }
        }
      }
    }

    // 8. Hardware SAES L1 Depth-Consistency Check
    is(sSAES_L1) {
      when(saesCls.io.l1Done) {
        l1Checked      := true.B
        curDepthMean   := saesCls.io.depthMeanOut
        curDepthVar    := saesCls.io.depthVarOut
        tileLevel      := saesCls.io.levelOut
        io.incSaesTile := true.B
        when(saesCls.io.levelOut === SAESLevel.sL1) {
          io.incSaesL1 := true.B
          val l1Cnt = Mux(io.config.saesL1Anchors < 4.U, 4.U, io.config.saesL1Anchors)
          pixQueueLen := l1Cnt
          when(l1Cnt > 4.U) {
            pixStep     := 4.U
            loadPixBeat := 0.U
            state       := sLoadCurPix
          }.otherwise {
            val newS2Pix   = s2CompactedPix + l1Cnt
            s2CompactedPix := newS2Pix
            val isLastTile = (tileIdx + 1.U >= totalTilesReg)
            when(newS2Pix >= p.peArraySize.U || isLastTile) {
              mmcuIssued := false.B
              state      := sS2MMCU
            }.otherwise {
              state := sS3Aggregate
            }
          }
        }.otherwise {
          io.incSaesFull := true.B
          pixQueueLen    := 16.U
          pixStep        := 4.U
          loadPixBeat    := 0.U
          state          := sLoadCurPix
        }
      }
    }

    // 9. Compacted S2 U-Net Refinement on Shared 48x48 MMCU
    is(sS2MMCU) {
      io.mmcuStage := StageTag.S2
      io.mmcuMode  := MMCUMode.mConv
      io.mmcuAct   := ActType.aGELU
      io.mmcuM     := s2CompactedPix
      io.mmcuK     := io.config.tileUnetK
      io.mmcuN     := numDepthReg
      when(!mmcuIssued) {
        io.mmcuStart := true.B
        mmcuIssued   := true.B
      }.elsewhen(io.mmcuDone) {
        s2CompactedPix := 0.U
        mmcuIssued     := false.B
        state          := Mux(tileLevel === SAESLevel.sFull, sS3MMCU, sS3Aggregate)
      }
    }

    // 10. On-Chip SAES Bilateral Soft-Assignment & Moment Matching
    is(sS3Aggregate) {
      when(!saesAgg.io.busy && !saesAgg.io.done) {
        saesAgg.io.start := true.B
      }.elsewhen(saesAgg.io.done) {
        aggScales    := saesAgg.io.outScales
        aggOpacities := saesAgg.io.outOpacities
        state        := sS3MMCU
      }
    }

    // 11. Compacted S3 Full-Resolution Gaussian Refinement & Head on Shared 48x48 MMCU
    // Each 1/4-res feature pixel maps to a 4x4 (16-pixel) full-resolution patch in S3!
    is(sS3MMCU) {
      val retained   = pixQueueLen
      val isLastTile = (tileIdx + 1.U >= totalTilesReg)
      val nextS3Pix  = s3CompactedPix + retained
      when(!mmcuIssued) {
        when(nextS3Pix >= p.peArraySize.U || isLastTile) {
          s3CompactedPix := nextS3Pix
          io.mmcuStart   := true.B
          io.mmcuStage   := StageTag.S3
          io.mmcuMode    := MMCUMode.mConv
          io.mmcuAct     := ActType.aReLU
          io.mmcuM       := nextS3Pix << 4
          io.mmcuK       := io.config.tileS3HeadK
          io.mmcuN       := io.config.tileS3HeadN
          mmcuIssued     := true.B
        }.otherwise {
          s3CompactedPix := nextS3Pix
          gguDescIdx     := 0.U
          state          := sWriteGGUDesc
        }
      }.otherwise {
        io.mmcuStage := StageTag.S3
        io.mmcuMode  := MMCUMode.mConv
        io.mmcuAct   := ActType.aReLU
        io.mmcuM     := s3CompactedPix << 4
        io.mmcuK     := io.config.tileS3HeadK
        io.mmcuN     := io.config.tileS3HeadN
        when(io.mmcuDone) {
          s3CompactedPix := 0.U
          mmcuIssued     := false.B
          gguDescIdx     := 0.U
          state          := sWriteGGUDesc
        }
      }
    }

    // 12a. Stream Retained Gaussian Descriptors into GGUArray's SyncReadMem (1/cycle)
    is(sWriteGGUDesc) {
      val retained = pixQueueLen
      val pIdx     = probeOrder(gguDescIdx(3, 0))
      val px       = (tileCol << 2) + pIdx(1, 0)
      val py       = (tileRow << 2) + (pIdx >> 2)
      val cIdx     = gguDescIdx(1, 0)
      val useAgg   = (tileLevel =/= SAESLevel.sFull) && (gguDescIdx < 4.U)

      io.gguDescWrEn             := true.B
      io.gguDescWrSlot           := (gguSlotBase + gguDescIdx)(5, 0)
      io.gguDescWrData.validMask := true.B
      io.gguDescWrData.pixelX    := px(9, 0)
      io.gguDescWrData.pixelY    := py(9, 0)
      io.gguDescWrData.depth     := tileDepths(pIdx)
      io.gguDescWrData.scaleX    := Mux(useAgg, aggScales(cIdx), probeLeadAttr(cIdx)(0))
      io.gguDescWrData.scaleY    := Mux(useAgg, aggScales(cIdx), probeLeadAttr(cIdx)(1))
      io.gguDescWrData.scaleZ    := Mux(useAgg, aggScales(cIdx), probeLeadAttr(cIdx)(2))
      io.gguDescWrData.quatW     := FixedPoint.Q4_12_ONE.S
      io.gguDescWrData.quatX     := 0.S
      io.gguDescWrData.quatY     := 0.S
      io.gguDescWrData.quatZ     := 0.S
      io.gguDescWrData.opacity   := Mux(useAgg, aggOpacities(cIdx), probeLeadAttr(cIdx)(3))
      for (c <- 0 until 3)  { io.gguDescWrData.shDC(c)    := probeLeadAttr(cIdx)(c % 4) }
      for (c <- 0 until 9)  { io.gguDescWrData.shBand1(c) := probeLeadAttr(cIdx)(c % 4) }
      for (c <- 0 until 15) { io.gguDescWrData.shBand2(c) := probeLeadAttr(cIdx)(c % 4) }

      when(gguDescIdx === 0.U) {
        tileBytesReg := (retained.pad(16) * beatsPerGReg.pad(16)).pad(32) << 5
      }
      when(gguDescIdx + 1.U >= retained) {
        state := sEnqueueGGU
      }.otherwise {
        gguDescIdx := gguDescIdx + 1.U
      }
    }

    // 12b. Enqueue Lightweight 80-bit GGUJobHeader (Overlaps S4 with Next Tile!)
    is(sEnqueueGGU) {
      val retained = pixQueueLen

      io.gguJobOut.valid             := true.B
      io.gguJobOut.bits.numGaussians := retained
      io.gguJobOut.bits.shDegree     := io.config.shDegree
      io.gguJobOut.bits.outAddr      := gaussOutCursor
      io.gguJobOut.bits.sramBaseSlot := gguSlotBase

      when(io.gguJobOut.fire) {
        io.addGaussBaseline := 16.U
        io.addGaussEmitted  := retained
        gaussOutCursor      := gaussOutCursor + tileBytesReg
        gguSlotBase         := (gguSlotBase + 16.U)(5, 0) // 4-tile ring buffer in 64-slot SRAM
        state               := sNextTile
      }
    }

    is(sNextTile) {
      when(tileIdx + 1.U >= totalTilesReg) {
        state := sDone
      }.otherwise {
        tileIdx         := tileIdx + 1.U
        tileBaseAddrReg := tileBaseAddrReg + (tileTotalBeats.pad(32) << 5)
        when(tileColReg + 1.U >= tilesPerRow) {
          tileColReg := 0.U
          tileRowReg := tileRowReg + 1.U
        }.otherwise {
          tileColReg := tileColReg + 1.U
        }
        tileBeatCnt := 0.U
        state       := sLoadTileCmd
      }
    }

    is(sDone) {
      state := sIdle
    }
  }
}
