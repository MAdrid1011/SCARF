package scarf.saes

import chisel3._
import chisel3.util._
import scarf.{ScarfParams, SAESLevel}

/**
  * SAESClassifier — 1 GHz 3-Stage Pipelined Probe-Driven Tile Path Classifier.
  *
  * Zero combinational dividers, max 1 multiply per stage (< 0.50 ns in 28 nm):
  *   - L0 Feature Variance (3-stage pipelined across 8 channels/cycle):
  *       Stage 1: mean + diff d_p = f_p - mean
  *       Stage 2: square sq_p = d_p * d_p
  *       Stage 3: 8-lane sum + 48-bit accumulate
  *       Final:   exact power-of-2 shift (`>> 9` for 4*128, `>> 8` for 4*64, `>> 10` for 4*256)
  *   - L1 Depth Consistency (2-stage pipelined):
  *       Stage 1: meanD + e_p = d_p - meanD
  *       Stage 2: e_p^2 sum >> 2 + threshold compare
  */
class SAESClassifier(p: ScarfParams) extends Module {
  val simdLanes = 8

  val io = IO(new Bundle {
    val saesEnabled    = Input(Bool())
    val featureDim     = Input(UInt(10.W))
    val featVarThresh  = Input(UInt(32.W))
    val depthVarThresh = Input(UInt(32.W))

    val startL0        = Input(Bool())
    val probeFeatRdCh  = Output(UInt(10.W))
    val probeFeats     = Input(Vec(4, Vec(simdLanes, SInt(p.dataWidth.W))))
    val l0Done         = Output(Bool())
    val l0Hit          = Output(Bool())
    val featVarOut     = Output(UInt(32.W))

    val startL1        = Input(Bool())
    val probeDepths    = Input(Vec(4, UInt(p.depthWidth.W)))
    val l1Done         = Output(Bool())
    val levelOut       = Output(SAESLevel())
    val depthMeanOut   = Output(UInt(p.depthWidth.W))
    val depthVarOut    = Output(UInt(32.W))
  })

  // ── 3-Stage Pipelined L0 Feature Variance FSM ──
  val sL0Idle :: sL0Accum :: sL0Flush1 :: sL0Flush2 :: sL0Shift :: sL0Done :: Nil = Enum(6)
  val l0State    = RegInit(sL0Idle)
  val chCursor   = RegInit(0.U(10.W))
  val featDimReg = RegInit(128.U(10.W))
  val sqDiffSum  = RegInit(0.U(48.W))
  val featVarReg = RegInit(0.U(32.W))
  val l0HitReg   = RegInit(false.B)

  // Pipeline Stage 1 -> 2: diffs (8 lanes x 4 probes)
  val p1Valid = RegInit(false.B)
  val p1Diffs = Reg(Vec(simdLanes, Vec(4, SInt(18.W))))

  // Pipeline Stage 2 -> 3: per-lane squared sum (8 lanes)
  val p2Valid  = RegInit(false.B)
  val p2LaneSq = Reg(Vec(simdLanes, UInt(38.W)))

  // Stage 2: square registered diffs (runs concurrently with Stage 1!)
  p2Valid := p1Valid
  when(p1Valid) {
    for (lane <- 0 until simdLanes) {
      val s0 = (p1Diffs(lane)(0) * p1Diffs(lane)(0)).asUInt
      val s1 = (p1Diffs(lane)(1) * p1Diffs(lane)(1)).asUInt
      val s2 = (p1Diffs(lane)(2) * p1Diffs(lane)(2)).asUInt
      val s3 = (p1Diffs(lane)(3) * p1Diffs(lane)(3)).asUInt
      p2LaneSq(lane) := s0 +& s1 +& s2 +& s3
    }
  }

  // Stage 3: reduce 8 lane squares and accumulate into 48-bit sqDiffSum
  when(p2Valid) {
    val stripeSum = p2LaneSq.reduce(_ +& _)
    sqDiffSum := sqDiffSum + stripeSum
  }

  io.probeFeatRdCh := chCursor
  io.l0Done        := l0State === sL0Done
  io.l0Hit         := l0HitReg
  io.featVarOut    := featVarReg

  switch(l0State) {
    is(sL0Idle) {
      p1Valid := false.B
      when(io.startL0) {
        chCursor   := 0.U
        featDimReg := Mux(io.featureDim === 0.U, 128.U, io.featureDim)
        sqDiffSum  := 0.U
        l0HitReg   := false.B
        when(io.saesEnabled) {
          l0State := sL0Accum
        }.otherwise {
          featVarReg := "hFFFFFFFF".U
          l0State    := sL0Done
        }
      }
    }

    is(sL0Accum) {
      p1Valid := true.B
      for (lane <- 0 until simdLanes) {
        val active = (chCursor + lane.U) < featDimReg
        val f0 = io.probeFeats(0)(lane).pad(18)
        val f1 = io.probeFeats(1)(lane).pad(18)
        val f2 = io.probeFeats(2)(lane).pad(18)
        val f3 = io.probeFeats(3)(lane).pad(18)
        val mean = (f0 + f1 + f2 + f3) >> 2
        p1Diffs(lane)(0) := Mux(active, f0 - mean, 0.S)
        p1Diffs(lane)(1) := Mux(active, f1 - mean, 0.S)
        p1Diffs(lane)(2) := Mux(active, f2 - mean, 0.S)
        p1Diffs(lane)(3) := Mux(active, f3 - mean, 0.S)
      }
      when(chCursor + simdLanes.U >= featDimReg) {
        l0State := sL0Flush1
      }.otherwise {
        chCursor := chCursor + simdLanes.U
      }
    }

    is(sL0Flush1) {
      p1Valid := false.B
      l0State := sL0Flush2
    }

    is(sL0Flush2) {
      p1Valid := false.B
      l0State := sL0Shift
    }

    is(sL0Shift) {
      // Exact power-of-2 division by (4 * featDim): 64->8, 128->9, 256->10 (ZERO comb `/`!)
      val varFull = Mux(
        featDimReg <= 64.U,
        sqDiffSum >> 8,
        Mux(featDimReg <= 128.U, sqDiffSum >> 9, sqDiffSum >> 10),
      )
      val var32 = Mux(varFull > "hFFFFFFFF".U, "hFFFFFFFF".U(32.W), varFull(31, 0))
      featVarReg := var32
      l0HitReg   := var32 < io.featVarThresh
      l0State    := sL0Done
    }

    is(sL0Done) {
      l0State := sL0Idle
    }
  }

  // ── 2-Stage Pipelined L1 Depth Consistency FSM ──
  val sL1Idle :: sL1Diff :: sL1Sq :: sL1Done :: Nil = Enum(4)
  val l1State      = RegInit(sL1Idle)
  val depthMeanReg = RegInit(0.U(p.depthWidth.W))
  val depthVarReg  = RegInit(0.U(32.W))
  val levelReg     = RegInit(SAESLevel.sFull)
  val dErrRegs     = Reg(Vec(4, SInt(18.W)))

  io.l1Done       := l1State === sL1Done
  io.levelOut     := levelReg
  io.depthMeanOut := depthMeanReg
  io.depthVarOut  := depthVarReg

  switch(l1State) {
    is(sL1Idle) {
      when(io.startL1) {
        when(io.saesEnabled) {
          l1State := sL1Diff
        }.otherwise {
          levelReg := SAESLevel.sFull
          l1State  := sL1Done
        }
      }
    }

    is(sL1Diff) {
      val d0 = io.probeDepths(0).zext.pad(18)
      val d1 = io.probeDepths(1).zext.pad(18)
      val d2 = io.probeDepths(2).zext.pad(18)
      val d3 = io.probeDepths(3).zext.pad(18)
      val meanD = ((d0 +& d1 +& d2 +& d3) >> 2).asSInt
      depthMeanReg := meanD(p.depthWidth - 1, 0).asUInt
      dErrRegs(0)  := d0 - meanD
      dErrRegs(1)  := d1 - meanD
      dErrRegs(2)  := d2 - meanD
      dErrRegs(3)  := d3 - meanD
      l1State      := sL1Sq
    }

    is(sL1Sq) {
      val sqD = ((dErrRegs(0) * dErrRegs(0)).asUInt +&
                 (dErrRegs(1) * dErrRegs(1)).asUInt +&
                 (dErrRegs(2) * dErrRegs(2)).asUInt +&
                 (dErrRegs(3) * dErrRegs(3)).asUInt) >> 2
      val varD32 = Mux(sqD > "hFFFFFFFF".U, "hFFFFFFFF".U(32.W), sqD(31, 0))
      depthVarReg := varD32
      levelReg    := Mux(varD32 < io.depthVarThresh, SAESLevel.sL1, SAESLevel.sFull)
      l1State     := sL1Done
    }

    is(sL1Done) {
      l1State := sL1Idle
    }
  }
}
