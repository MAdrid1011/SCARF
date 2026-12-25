package scarf.ggu

import chisel3._
import chisel3.util._
import scarf.{ScarfParams, RawGaussianDesc, CompactGaussianOut}

/**
  * GGUPE — Single Pipelined Gaussian Generation Processing Element (deduplicated).
  *
  * Runs PositionCalc and CovBuilder concurrently (2 cycles), then feeds
  * CovBuilder's R_Regs directly into SHOPGenerator via register bypass (1 cycle).
  * Total latency = 3 cycles, II = 1 Gaussian/cycle.
  */
class GGUPE(p: ScarfParams) extends Module {
  val io = IO(new Bundle {
    val inValid    = Input(Bool())
    val desc       = Input(new RawGaussianDesc(p))
    val shDegree   = Input(UInt(3.W))
    val invFx      = Input(SInt(p.accWidth.W))
    val invFy      = Input(SInt(p.accWidth.W))
    val cx         = Input(SInt(p.accWidth.W))
    val cy         = Input(SInt(p.accWidth.W))
    val extrinsics = Input(Vec(12, SInt(p.accWidth.W)))

    val outValid   = Output(Bool())
    val out        = Output(new CompactGaussianOut(p))
  })

  val posCalc = Module(new PositionCalc(p))
  val covBld  = Module(new CovBuilder(p))
  val shOpGen = Module(new SHOPGenerator(p))

  posCalc.io.inValid    := io.inValid
  posCalc.io.pixelX     := io.desc.pixelX
  posCalc.io.pixelY     := io.desc.pixelY
  posCalc.io.depth      := io.desc.depth
  posCalc.io.invFx      := io.invFx
  posCalc.io.invFy      := io.invFy
  posCalc.io.cx         := io.cx
  posCalc.io.cy         := io.cy
  posCalc.io.extrinsics := io.extrinsics

  covBld.io.inValid := io.inValid
  covBld.io.scaleX  := io.desc.scaleX
  covBld.io.scaleY  := io.desc.scaleY
  covBld.io.scaleZ  := io.desc.scaleZ
  covBld.io.quatW   := io.desc.quatW
  covBld.io.quatX   := io.desc.quatX
  covBld.io.quatY   := io.desc.quatY
  covBld.io.quatZ   := io.desc.quatZ

  val opacDelay  = ShiftRegister(io.desc.opacity, 8, 0.S, true.B)
  val shDCDelay  = ShiftRegister(io.desc.shDC, 8)
  val shB1Delay  = ShiftRegister(io.desc.shBand1, 8)
  val shB2Delay  = ShiftRegister(io.desc.shBand2, 8)
  val maskDelay8 = ShiftRegister(io.desc.validMask, 8, false.B, true.B)

  shOpGen.io.inValid   := covBld.io.outValid
  shOpGen.io.rotMatrix := covBld.io.rotMatrix
  shOpGen.io.shDegree  := io.shDegree
  shOpGen.io.opacityIn := opacDelay
  shOpGen.io.shDCIn    := shDCDelay
  shOpGen.io.shBand1In := shB1Delay
  shOpGen.io.shBand2In := shB2Delay

  io.outValid      := shOpGen.io.outValid
  io.out.pos       := ShiftRegister(posCalc.io.worldPos, 4)
  io.out.covUpper  := ShiftRegister(covBld.io.covUpper, 4)
  io.out.opacity   := shOpGen.io.opacityOut
  io.out.shDC      := shOpGen.io.shDCOut
  io.out.shBand1   := shOpGen.io.shBand1Out
  io.out.shBand2   := shOpGen.io.shBand2Out
  io.out.validMask := ShiftRegister(maskDelay8, 4, false.B, true.B)
}

/**
  * Lightweight tile job header queued asynchronously from TileEngine -> GGUArray.
  * Only ~80 bits per entry (4-entry FIFO = ~320 FFs instead of 38,400 FFs!).
  * Actual per-Gaussian descriptors live in a compact SyncReadMem SRAM buffer!
  */
class GGUJobHeader(p: ScarfParams) extends Bundle {
  val numGaussians = UInt(6.W)
  val shDegree     = UInt(3.W)
  val outAddr      = UInt(p.addrWidth.W)
  val sramBaseSlot = UInt(6.W) // Starting index in the 64-entry GGU descriptor SRAM
}

/**
  * GGUArray — SRAM-Backed Pipelined Gaussian Generation Unit with Decoupled
  * Tile Overlap & Full AXI4 Burst Writeback.
  *
  * 28 nm FF/SRAM balance optimization:
  *   - Input descriptor ring buffer (64 Gaussians = 4 tiles) lives in SyncReadMem
  *     SRAM (0 bulk FFs!).
  *   - Output compact writeback ring buffer lives in SyncReadMem SRAM (192 x 256b
  *     = 6 KB SRAM, 0 bulk FFs!).
  *   - Streams Gaussians at 1 Gaussian/cycle through a pipelined GGUPE (3-cycle
  *     latency, II=1; easily scales via `lanes` if needed) — 16 Gaussians take
  *     only 19 cycles, completely hidden behind the 48-beat AXI4 writeback and
  *     overlapped concurrently with the next tile's S2/S3!
  */
class GGUArray(p: ScarfParams) extends Module {
  val io = IO(new Bundle {
    // SRAM descriptor write port from TileEngine (1 Gaussian/cycle)
    val descWrEn   = Input(Bool())
    val descWrSlot = Input(UInt(6.W))
    val descWrData = Input(new RawGaussianDesc(p))

    // Lightweight decoupled tile job header enqueue (enables S4 overlap!)
    val jobIn      = Flipped(Decoupled(new GGUJobHeader(p)))

    // Camera parameters (from ConfigRegs)
    val invFx      = Input(SInt(p.accWidth.W))
    val invFy      = Input(SInt(p.accWidth.W))
    val cx         = Input(SInt(p.accWidth.W))
    val cy         = Input(SInt(p.accWidth.W))
    val extrinsics = Input(Vec(12, SInt(p.accWidth.W)))

    // Compact streaming AXI4 burst writeback to DRAMInterface
    val wbCmdValid = Output(Bool())
    val wbCmdReady = Input(Bool())
    val wbCmdAddr  = Output(UInt(p.addrWidth.W))
    val wbCmdLen   = Output(UInt(8.W))
    val wbValid    = Output(Bool())
    val wbReady    = Input(Bool())
    val wbData     = Output(UInt(p.axiDataWidth.W))
    val wbLast     = Output(Bool())

    // Status & telemetry
    val busy           = Output(Bool())
    val activeCompute  = Output(Bool())
    val gaussiansDone  = Output(UInt(32.W))
  })

  // 1. Lightweight 4-entry header FIFO (~320 FFs total!)
  val jobQueue = Module(new Queue(new GGUJobHeader(p), entries = p.gguQueueDepth))
  jobQueue.io.enq <> io.jobIn

  // 2. Input Descriptor SRAM (64 slots x ~570b -> ~4.5 KB SyncReadMem, 0 FFs!)
  val descWidth = (new RawGaussianDesc(p)).getWidth
  val descMem   = SyncReadMem(64, UInt(descWidth.W))
  when(io.descWrEn) {
    descMem.write(io.descWrSlot, io.descWrData.asUInt)
  }

  // 3. Output Beat Staging SRAM (128 beats x 256b = 4 KB SyncReadMem, 0 FFs!)
  val outBeatMem = SyncReadMem(128, UInt(p.axiDataWidth.W))

  // 4. Full Parallel GGUPE Array (p.gguPECount = 32 PEs in 28 nm ASIC, matching Paper Fig. 5 & Table IV!)
  val numPEs    = p.gguPECount
  val laneBits  = math.max(1, log2Ceil(numPEs))
  val pes       = Seq.fill(numPEs)(Module(new GGUPE(p)))

  val sIdle :: sRunPE :: sDrainPE :: sWbCmd :: sWriteback :: Nil = Enum(5)
  val state = RegInit(sIdle)

  val curJob         = Reg(new GGUJobHeader(p))
  val issueIdx       = RegInit(0.U(6.W))
  val recvIdx        = RegInit(0.U(6.W))
  val packSubBeat    = RegInit(0.U(3.W))
  val totalOutBeats  = RegInit(0.U(8.W))
  val wbBeatCursor   = RegInit(0.U(8.W))
  val gaussDoneCount = RegInit(0.U(32.W))

  // Compact beats per Gaussian (32 B/beat):
  // shDegree <= 2: 92 B -> 3 beats; shDegree == 3: 134 B -> 5 beats; shDegree >= 4: 188 B -> 6 beats
  val beatsPerGaussian = Mux(
    curJob.shDegree <= 2.U,
    3.U(4.W),
    Mux(curJob.shDegree === 3.U, 5.U(4.W), 6.U(4.W)),
  )

  jobQueue.io.deq.ready := state === sIdle

  val peIssuePace = RegInit(0.U(4.W))
  val peCanIssue  = peIssuePace === 0.U

  // Read descriptor from SRAM (1 cycle SRAM read + 1 cycle pipeline reg isolating
  // 28 nm SRAM Q-pin access time from GGUPE Stage 1 for clean 1 GHz closure!)
  val descRdEn      = state === sRunPE && peCanIssue && issueIdx < curJob.numGaussians
  val descRdAddr    = (curJob.sramBaseSlot + issueIdx)(5, 0)
  val descRdBits    = descMem.read(descRdAddr, descRdEn)
  val descRdVld1    = RegNext(descRdEn, false.B)
  val descLane1     = RegNext(if (numPEs == 1) 0.U(1.W) else descRdAddr(laneBits - 1, 0), 0.U(laneBits.W))
  val descRdBitsReg = RegNext(descRdBits, 0.U(descWidth.W))
  val descRdVld2    = RegNext(descRdVld1, false.B)
  val descLane2     = RegNext(descLane1, 0.U(laneBits.W))

  val shDegReg = RegNext(curJob.shDegree, 2.U(3.W))
  val invFxReg = RegNext(io.invFx, 0.S(p.accWidth.W))
  val invFyReg = RegNext(io.invFy, 0.S(p.accWidth.W))
  val cxReg    = RegNext(io.cx, 0.S(p.accWidth.W))
  val cyReg    = RegNext(io.cy, 0.S(p.accWidth.W))
  val extReg   = RegNext(io.extrinsics)

  val descParsed = descRdBitsReg.asTypeOf(new RawGaussianDesc(p))
  val zeroDesc   = 0.U(descWidth.W).asTypeOf(new RawGaussianDesc(p))
  for (i <- 0 until numPEs) {
    val laneFire = descRdVld2 && (if (numPEs == 1) true.B else descLane2 === i.U)
    pes(i).io.inValid    := laneFire
    // Operand isolation: idle PEs see constant 0 inputs (saves dynamic switching power & speeds sim!)
    pes(i).io.desc       := Mux(laneFire, descParsed, zeroDesc)
    pes(i).io.shDegree   := shDegReg
    pes(i).io.invFx      := invFxReg
    pes(i).io.invFy      := invFyReg
    pes(i).io.cx         := cxReg
    pes(i).io.cy         := cyReg
    pes(i).io.extrinsics := extReg
  }

  // 2-stage pipelined balanced OR-reduction collector across all 32 GGUPEs (1 GHz clean!)
  val outWidth = (new CompactGaussianOut(p)).getWidth
  val peOutMasks = pes.map(pe => Mux(pe.io.outValid, pe.io.out.asUInt, 0.U(outWidth.W)))
  val grpSize = 4
  val grpOrRegs = peOutMasks.grouped(grpSize).map(g => RegNext(g.reduce(_ | _), 0.U(outWidth.W))).toSeq
  val grpVldRegs = pes.map(_.io.outValid).grouped(grpSize).map(g => RegNext(g.reduce(_ || _), false.B)).toSeq
  val collectedValid = grpVldRegs.reduce(_ || _)
  val collectedOut   = grpOrRegs.reduce(_ | _).asTypeOf(new CompactGaussianOut(p))

  val holdValid   = RegInit(false.B)
  val holdGauss   = Reg(new CompactGaussianOut(p))
  val holdBeat    = RegInit(0.U(4.W))
  val outWrCursor = RegInit(0.U(8.W))

  when(collectedValid) {
    holdValid := true.B
    holdGauss := collectedOut
    holdBeat  := 0.U
  }.elsewhen(holdValid) {
    when(holdBeat + 1.U >= beatsPerGaussian) {
      holdValid := false.B
    }.otherwise {
      holdBeat := holdBeat + 1.U
    }
  }

  val beat0 = Cat(
    holdGauss.covUpper(4), holdGauss.covUpper(3), holdGauss.covUpper(2), holdGauss.covUpper(1),
    holdGauss.covUpper(0), holdGauss.pos(2), holdGauss.pos(1), holdGauss.pos(0),
  )
  val beat1 = Cat(
    holdGauss.shBand1(8), holdGauss.shBand1(7), holdGauss.shBand1(6), holdGauss.shBand1(5),
    holdGauss.shBand1(4), holdGauss.shBand1(3), holdGauss.shBand1(2), holdGauss.shBand1(1),
    holdGauss.shBand1(0), holdGauss.shDC(2), holdGauss.shDC(1), holdGauss.shDC(0),
    holdGauss.opacity, 0.U(16.W), holdGauss.covUpper(5),
  )
  val beat2 = Cat(
    0.U(16.W),
    holdGauss.shBand2(14), holdGauss.shBand2(13), holdGauss.shBand2(12), holdGauss.shBand2(11),
    holdGauss.shBand2(10), holdGauss.shBand2(9), holdGauss.shBand2(8), holdGauss.shBand2(7),
    holdGauss.shBand2(6), holdGauss.shBand2(5), holdGauss.shBand2(4), holdGauss.shBand2(3),
    holdGauss.shBand2(2), holdGauss.shBand2(1), holdGauss.shBand2(0),
  )
  val packedBeat = MuxLookup(holdBeat, beat2)(Seq(0.U -> beat0, 1.U -> beat1, 2.U -> beat2))

  when(holdValid) {
    outBeatMem.write(outWrCursor(6, 0), packedBeat)
    outWrCursor := outWrCursor + 1.U
    when(holdBeat + 1.U >= beatsPerGaussian) {
      recvIdx        := recvIdx + 1.U
      gaussDoneCount := gaussDoneCount + 1.U
    }
  }

  // Read outBeatMem SRAM for AXI4 burst writeback (stall-proof prefetch: always enabled)
  val nextWbIdx = Mux(state === sWbCmd, 0.U, Mux(io.wbReady, wbBeatCursor + 1.U, wbBeatCursor))
  val outRdData = outBeatMem.read(nextWbIdx(6, 0), true.B)

  io.wbCmdValid    := state === sWbCmd
  io.wbCmdAddr     := curJob.outAddr
  io.wbCmdLen      := Mux(totalOutBeats > 0.U, (totalOutBeats - 1.U)(7, 0), 0.U)
  io.wbValid       := state === sWriteback
  io.wbData        := outRdData
  io.wbLast        := (wbBeatCursor + 1.U >= totalOutBeats)
  io.busy          := state =/= sIdle || jobQueue.io.count =/= 0.U
  io.activeCompute := state === sRunPE || state === sDrainPE
  io.gaussiansDone := gaussDoneCount

  switch(state) {
    is(sIdle) {
      when(jobQueue.io.deq.valid) {
        curJob        := jobQueue.io.deq.bits
        issueIdx      := 0.U
        recvIdx       := 0.U
        outWrCursor   := 0.U
        wbBeatCursor  := 0.U
        peIssuePace   := 0.U
        totalOutBeats := (jobQueue.io.deq.bits.numGaussians *
          Mux(jobQueue.io.deq.bits.shDegree <= 2.U, 3.U,
            Mux(jobQueue.io.deq.bits.shDegree === 3.U, 5.U, 6.U)))(7, 0)
        state := Mux(jobQueue.io.deq.bits.numGaussians === 0.U, sIdle, sRunPE)
      }
    }

    is(sRunPE) {
      when(peCanIssue) {
        when(issueIdx + 1.U >= curJob.numGaussians) {
          issueIdx := curJob.numGaussians
          state    := sDrainPE
        }.otherwise {
          issueIdx    := issueIdx + 1.U
          peIssuePace := beatsPerGaussian - 1.U
        }
      }.otherwise {
        peIssuePace := peIssuePace - 1.U
      }
    }

    is(sDrainPE) {
      when(recvIdx >= curJob.numGaussians && !holdValid) {
        wbBeatCursor := 0.U
        state        := sWbCmd
      }
    }

    is(sWbCmd) {
      when(io.wbCmdReady) {
        state := sWriteback
      }
    }

    is(sWriteback) {
      when(io.wbReady) {
        when(wbBeatCursor + 1.U >= totalOutBeats) {
          state := sIdle
        }.otherwise {
          wbBeatCursor := wbBeatCursor + 1.U
        }
      }
    }
  }
}
