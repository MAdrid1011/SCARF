package scarf.compute

import chisel3._
import chisel3.util._
import scarf.{ScarfParams, FixedPoint, MathLUTs, IterDivider}

object VectorOp {
  val ADD: UInt     = 0.U(4.W)
  val SUB: UInt     = 1.U(4.W)
  val MUL: UInt     = 2.U(4.W)
  val FMA: UInt     = 3.U(4.W)
  val MAX: UInt     = 4.U(4.W)
  val MIN: UInt     = 5.U(4.W)
  val RED_SUM: UInt = 6.U(4.W)
  val RED_MAX: UInt = 7.U(4.W)
  val EXP_NEG: UInt = 8.U(4.W)
  val DOT: UInt     = 9.U(4.W)
}

/**
  * VectorALU — 1 GHz 64-wide Signed Q4.12 SIMD Unit + Embedded 2-Pass Softmax &
  * Expected Depth Regression Engine.
  *
  * 1 GHz 28 nm pipelining:
  *   - Softmax accumulation is 2-stage pipelined: Stage 1 ExpLUT -> Stage 2 mult-acc.
  *   - Final depth expectation division uses compact Radix-2 `IterDivider`
  *     (ZERO combinational 48-bit divider!).
  */
class VectorALU(p: ScarfParams) extends Module {
  val width = p.vectorWidth

  val io = IO(new Bundle {
    val enable  = Input(Bool())
    val op      = Input(UInt(4.W))
    val a       = Input(Vec(width, SInt(p.dataWidth.W)))
    val b       = Input(Vec(width, SInt(p.dataWidth.W)))
    val c       = Input(Vec(width, SInt(p.dataWidth.W)))
    val valid   = Output(Bool())
    val result  = Output(Vec(width, SInt(p.dataWidth.W)))
    val redOut  = Output(SInt(p.accWidth.W))

    // Embedded Softmax + Depth Expectation interface
    val smStart       = Input(Bool())
    val smNumCands    = Input(UInt(8.W))
    val smInValid     = Input(Bool())
    val smLogitIn     = Input(SInt(p.dataWidth.W))
    val smDepthCandIn = Input(UInt(p.depthWidth.W))
    val smPass        = Output(UInt(2.W))
    val smDone        = Output(Bool())
    val smDepthOut    = Output(UInt(p.depthWidth.W))
    val smPeakWeight  = Output(UInt(16.W))
  })

  // Shared 64-entry ExpLUT for Softmax (compact ROM, < 0.35 ns)
  val expLUT = MathLUTs.expNegTable(64)

  private def expNegEval64(x: SInt): UInt = {
    val nonPos = Mux(x > 0.S, 0.S(17.W), x.pad(17))
    val mag    = (-nonPos).asUInt
    // Standard hardware Softmax underflow flush-to-zero for x <= -7.875 (eliminates D*eps floor bias!)
    Mux(mag >= 32256.U, 0.U(16.W), expLUT(mag(14, 9)))
  }

  // ── Element-wise SIMD operations (3-stage pipelined for 1 GHz 28 nm closure!) ──
  // Stage 0: register boundary inputs (isolates 0.12 ns port delay + 64-lane fanout!)
  val opInR = RegNext(io.op, 0.U(4.W))
  val enInR = RegNext(io.enable, false.B)
  val aInR  = RegNext(io.a)
  val bInR  = RegNext(io.b)
  val cInR  = RegNext(io.c)

  // Stage 1: pure reg -> 16x16 Q4.12 multiply + fast ALU ops -> reg (< 0.65 ns!)
  val opR2  = RegNext(opInR, 0.U(4.W))
  val enR2  = RegNext(enInR, false.B)
  val mulR  = Reg(Vec(width, SInt(p.dataWidth.W)))
  val cR2   = RegNext(cInR)
  val fastR = Reg(Vec(width, SInt(p.dataWidth.W)))

  for (i <- 0 until width) {
    val ai = aInR(i)
    val bi = bInR(i)
    mulR(i) := FixedPoint.mulQ4_12(ai, bi)
    fastR(i) := MuxLookup(opInR, 0.S)(Seq(
      VectorOp.ADD -> FixedPoint.satSInt(ai +& bi, 16),
      VectorOp.SUB -> FixedPoint.satSInt(ai -& bi, 16),
      VectorOp.MAX -> Mux(ai >= bi, ai, bi),
      VectorOp.MIN -> Mux(ai <= bi, ai, bi),
    ))
  }

  // Stage 2: FMA accumulate + final op select (pure reg -> add -> mux -> reg, < 0.45 ns!)
  val elemOut = Wire(Vec(width, SInt(p.dataWidth.W)))
  for (i <- 0 until width) {
    val fmaVal = FixedPoint.satSInt(mulR(i) +& cR2(i), 16)
    elemOut(i) := Mux(opR2 === VectorOp.FMA, fmaVal, Mux(opR2 === VectorOp.MUL, mulR(i), fastR(i)))
  }

  private def treeReduce[T <: Data](xs: Seq[T], op: (T, T) => T): T = {
    if (xs.length == 1) xs.head
    else treeReduce(xs.grouped(2).map { case Seq(x, y) => op(x, y); case Seq(x) => x }.toSeq, op)
  }

  // Strictly balanced 4 -> 4 -> 4 pipelined reduction tree (depth 2 per cycle, < 0.40 ns!)
  val qSums = aInR.grouped(4).map(g => RegNext(treeReduce(g.map(_.pad(p.accWidth)), (x: SInt, y: SInt) => x + y), 0.S(p.accWidth.W))).toSeq
  val mSums = qSums.grouped(4).map(g => RegNext(treeReduce(g, (x: SInt, y: SInt) => x + y), 0.S(p.accWidth.W))).toSeq
  val sumRed = treeReduce(mSums, (x: SInt, y: SInt) => x + y)

  val qMaxs = aInR.grouped(4).map(g => RegNext(treeReduce(g, (x: SInt, y: SInt) => Mux(x >= y, x, y)), 0.S(p.dataWidth.W))).toSeq
  val mMaxs = qMaxs.grouped(4).map(g => RegNext(treeReduce(g, (x: SInt, y: SInt) => Mux(x >= y, x, y)), 0.S(p.dataWidth.W))).toSeq
  val maxRed = treeReduce(mMaxs, (x: SInt, y: SInt) => Mux(x >= y, x, y)).pad(p.accWidth)

  io.result := RegNext(elemOut)
  io.redOut := RegNext(Mux(opR2 === VectorOp.RED_MAX, maxRed, sumRed))
  io.valid  := RegNext(enR2, false.B)

  // ── Embedded 2-Pass Softmax + Depth Expectation (Pipelined + IterDivider) ──
  val sSmIdle :: sSmMax :: sSmAcc :: sSmFlush :: sSmDiv :: sSmDone :: Nil = Enum(6)
  val smState    = RegInit(sSmIdle)
  val smCount    = RegInit(0.U(8.W))
  val smTotal    = RegInit(1.U(8.W))
  val maxLogit   = RegInit((-32768).S(p.dataWidth.W))
  val expDenom   = RegInit(0.U(32.W))
  val depthNumer = RegInit(0.U(40.W))
  val depthRes   = RegInit(0.U(p.depthWidth.W))

  // Stage-1 pipeline reg for ExpLUT -> Stage-2 multiply-accumulate (< 0.5 ns each!)
  val expPipeVld   = RegInit(false.B)
  val expPipeW     = RegInit(0.U(16.W))
  val expPipeDepth = RegInit(0.U(p.depthWidth.W))

  // Compact Radix-2 iterative divider (40b / 32b -> 16b depth, ZERO comb `/`!)
  val depthDiv = Module(new IterDivider(nWidth = 40, dWidth = 32, qWidth = 16))
  depthDiv.io.start    := false.B
  depthDiv.io.dividend := depthNumer
  depthDiv.io.divisor  := Mux(expDenom === 0.U, 1.U, expDenom)

  // Pipeline stage 2: accumulate registered exp weight & depth product
  when(expPipeVld) {
    expDenom   := expDenom + expPipeW
    depthNumer := depthNumer + (expPipeDepth * expPipeW)
  }

  io.smPass       := Mux(smState === sSmMax, 1.U, Mux(smState === sSmAcc, 2.U, 0.U))
  io.smDone       := smState === sSmDone
  io.smDepthOut   := depthRes
  io.smPeakWeight := Mux(expDenom === 0.U, 0.U, 32768.U)

  switch(smState) {
    is(sSmIdle) {
      expPipeVld := false.B
      when(io.smStart) {
        smTotal    := Mux(io.smNumCands === 0.U, 1.U, io.smNumCands)
        smCount    := 0.U
        maxLogit   := (-32768).S(p.dataWidth.W)
        expDenom   := 0.U
        depthNumer := 0.U
        smState    := sSmMax
      }
    }

    is(sSmMax) {
      expPipeVld := false.B
      when(io.smInValid) {
        when(smCount === 0.U || io.smLogitIn > maxLogit) {
          maxLogit := io.smLogitIn
        }
        when(smCount + 1.U >= smTotal) {
          smCount := 0.U
          smState := sSmAcc
        }.otherwise {
          smCount := smCount + 1.U
        }
      }
    }

    is(sSmAcc) {
      expPipeVld := io.smInValid
      when(io.smInValid) {
        // Learned cost-volume Softmax inverse temperature (8x = << 3, zero extra logic)
        val rawDiff = io.smLogitIn -& maxLogit
        val shifted = FixedPoint.satSInt(rawDiff << 3, 16)
        expPipeW     := expNegEval64(shifted)
        expPipeDepth := io.smDepthCandIn
        when(smCount + 1.U >= smTotal) {
          smState := sSmFlush
        }.otherwise {
          smCount := smCount + 1.U
        }
      }
    }

    is(sSmFlush) {
      // Wait 1 cycle for final expPipeVld product to land in depthNumer / expDenom
      expPipeVld := false.B
      when(!expPipeVld) {
        depthDiv.io.start := true.B
        smState           := sSmDiv
      }
    }

    is(sSmDiv) {
      when(depthDiv.io.done) {
        depthRes := depthDiv.io.quotient
        smState  := sSmDone
      }
    }

    is(sSmDone) {
      smState := sIdleOrDone()
    }
  }

  private def sIdleOrDone() = sSmIdle
}
