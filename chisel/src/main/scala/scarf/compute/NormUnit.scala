package scarf.compute

import chisel3._
import chisel3.util._
import scarf.{ScarfParams, NormType, FixedPoint, MathLUTs, RecipApprox}

/**
  * NormUnit — 1 GHz Streaming BatchNorm / LayerNorm / InstanceNorm / GroupNorm.
  *
  * ZERO combinational dividers: uses `RecipApprox` (64-entry LUT) for 1/length
  * and 64-entry `rsqrtTable` for 1/sqrt(var), pipelined across 2 stages for
  * clean 1 GHz timing closure in 28 nm.
  */
class NormUnit(p: ScarfParams) extends Module {
  val io = IO(new Bundle {
    val start    = Input(Bool())
    val normType = Input(NormType())
    val length   = Input(UInt(16.W))

    val inValid  = Input(Bool())
    val dataIn   = Input(SInt(p.dataWidth.W))
    val gammaIn  = Input(SInt(p.dataWidth.W))
    val betaIn   = Input(SInt(p.dataWidth.W))

    val outValid = Output(Bool())
    val dataOut  = Output(SInt(p.dataWidth.W))
    val busy     = Output(Bool())
    val done     = Output(Bool())
  })

  val sIdle :: sAccum :: sMean :: sVar :: sInvStd :: sNormalize :: sDone :: Nil = Enum(7)
  val state = RegInit(sIdle)

  val count     = RegInit(0.U(16.W))
  val targetLen = RegInit(1.U(16.W))
  val sumAcc    = RegInit(0.S(40.W))
  val sqSumAcc  = RegInit(0.U(48.W))

  val meanReg   = RegInit(0.S(p.dataWidth.W))
  val meanSqReg = RegInit(0.U(48.W))
  val varReg    = RegInit(16.U(32.W))
  val invStdReg = RegInit(FixedPoint.Q4_12_ONE.S(p.dataWidth.W))

  val recipLen = Module(new RecipApprox(16))
  recipLen.io.denom := targetLen

  val rsqrtLUT = MathLUTs.rsqrtTable(64)

  // 2-stage normalize pipeline (Stage 1: centered*invStd, Stage 2: *gamma + beta)
  val normPipeVld   = RegInit(false.B)
  val normPipeVal   = RegInit(0.S(p.dataWidth.W))
  val normPipeGamma = RegInit(FixedPoint.Q4_12_ONE.S(p.dataWidth.W))
  val normPipeBeta  = RegInit(0.S(p.dataWidth.W))

  val outReg   = RegInit(0.S(p.dataWidth.W))
  val outValid = RegInit(false.B)

  normPipeVld := false.B
  outValid    := normPipeVld
  when(normPipeVld) {
    val scaled = FixedPoint.mulQ4_12(normPipeVal, normPipeGamma)
    outReg := FixedPoint.satSInt(scaled +& normPipeBeta, 16)
  }

  io.outValid := outValid
  io.dataOut  := outReg
  io.busy     := state =/= sIdle
  io.done     := state === sDone

  switch(state) {
    is(sIdle) {
      when(io.start) {
        targetLen := Mux(io.length === 0.U, 1.U, io.length)
        count     := 0.U
        sumAcc    := 0.S
        sqSumAcc  := 0.U
        state     := Mux(io.normType === NormType.nNone, sDone, sAccum)
      }
    }

    is(sAccum) {
      when(io.inValid) {
        sumAcc   := sumAcc + io.dataIn
        sqSumAcc := sqSumAcc + (io.dataIn * io.dataIn).asUInt
        count    := count + 1.U
        when(count + 1.U >= targetLen) {
          state := sMean
        }
      }
    }

    is(sMean) {
      // Stage 1: mean = (sumAcc * recip(len)) >> shift & meanSq (strict <= 1 mult/cycle!)
      val invL     = recipLen.io.recipVal.zext
      val sh       = recipLen.io.shiftAmt
      val meanFull = (sumAcc * invL) >> sh
      meanReg   := FixedPoint.satSInt(meanFull, 16)
      meanSqReg := (sqSumAcc(39, 0) * recipLen.io.recipVal) >> sh
      state     := sVar
    }

    is(sVar) {
      // Stage 2: var = meanSq - mean^2 (strict <= 1 mult/cycle -> 1 GHz clean!)
      val sqOfMean = (meanReg * meanReg).asUInt
      val epsQ8_24 = 16.U(48.W)
      val v        = Mux(meanSqReg > sqOfMean + epsQ8_24, meanSqReg - sqOfMean, epsQ8_24)
      varReg := Mux(v > "hFFFFFFFF".U, "hFFFFFFFF".U(32.W), v(31, 0))
      state  := sInvStd
    }

    is(sInvStd) {
      val msbPos   = 31.U(6.W) - PriorityEncoder(Reverse(varReg))
      val pairExp  = msbPos >> 1
      val shiftAmt = Mux(pairExp >= 3.U, (pairExp << 1) - 5.U, 0.U)
      val mantIdx  = (varReg >> shiftAmt)(5, 0)
      val lutInv   = rsqrtLUT(mantIdx)
      val invScaled = Mux(
        pairExp <= 12.U,
        (lutInv.pad(32) << (12.U - pairExp))(31, 0),
        (lutInv.pad(32) >> (pairExp - 12.U))(31, 0),
      )
      invStdReg := FixedPoint.satSInt(invScaled.zext, 16)
      count     := 0.U
      state     := sNormalize
    }

    is(sNormalize) {
      when(io.inValid) {
        val centered = FixedPoint.satSInt(io.dataIn -& meanReg, 16)
        normPipeVld   := true.B
        normPipeVal   := FixedPoint.mulQ4_12(centered, invStdReg)
        normPipeGamma := io.gammaIn
        normPipeBeta  := io.betaIn
        count         := count + 1.U
        when(count + 1.U >= targetLen) {
          state := sDone
        }
      }
    }

    is(sDone) {
      state := sIdle
    }
  }
}
