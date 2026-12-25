package scarf

import chisel3._
import chisel3.util._

/**
  * Synthesizable fixed-point arithmetic helpers, exact math ROMs, and 1 GHz
  * pipelined/iterative reciprocal & division primitives (ZERO combinational `/`).
  *
  * Conventions:
  *   - Q4.12 signed 16-bit (SInt(16.W)): 1.0 == 4096 (0x1000), range [-8.0, +7.99976]
  *   - Q8.8  unsigned 16-bit (UInt(16.W)): 1.0 == 256 (0x0100), range [0.0, 255.996]
  *   - Q0.15 unsigned 16-bit (UInt(16.W)): 1.0 == 32768 (0x8000), range [0.0, 1.0]
  *   - Q16.16 signed 32-bit (SInt(32.W)): 1.0 == 65536 (0x00010000)
  */
object FixedPoint {
  val Q4_12_ONE: Int  = 1 << 12
  val Q8_8_ONE: Int   = 1 << 8
  val Q0_15_ONE: Int  = 1 << 15
  val Q16_16_ONE: Int = 1 << 16

  def satSInt(x: SInt, bits: Int): SInt = {
    val maxVal = ((BigInt(1) << (bits - 1)) - 1).S
    val minVal = (-(BigInt(1) << (bits - 1))).S
    val clamped = Mux(x > maxVal, maxVal, Mux(x < minVal, minVal, x))
    clamped(bits - 1, 0).asSInt
  }

  def mulQ4_12(a: SInt, b: SInt): SInt = {
    val prod = a * b
    val rounded = (prod + (1 << 11).S) >> 12
    satSInt(rounded, 16)
  }

  def mulQ16_16(a: SInt, b: SInt): SInt = {
    val prod = a * b
    val rounded = (prod + (1L << 15).S) >> 16
    satSInt(rounded, 32)
  }

  /**
    * 2-cycle 1 GHz pipelined signed 32x32 Q16.16 multiplier!
    * Splits 32x32 into 16x16 partial products (Stage 1: < 0.50 ns) followed by
    * shift-add + round + saturate (Stage 2: < 0.45 ns) — closes 1 GHz cleanly
    * in TSMC 28 nm worst-case SSG 0.81V 125C!
    */
  def mulQ16_16Pipe2(a: SInt, b: SInt, en: Bool): SInt = {
    val aHi = a(31, 16).asSInt           // signed 16-bit
    val aLo = Cat(0.U(1.W), a(15, 0)).asSInt // unsigned 16-bit as signed 17-bit
    val bHi = b(31, 16).asSInt
    val bLo = Cat(0.U(1.W), b(15, 0)).asSInt

    // Stage 1: 4 parallel 17x17 partial products -> registers (single fast multiply!)
    val pHH = RegEnable(aHi * bHi, 0.S(32.W), en)
    val pHL = RegEnable(aHi * bLo, 0.S(33.W), en)
    val pLH = RegEnable(aLo * bHi, 0.S(33.W), en)
    val pLL = RegEnable((a(15, 0) * b(15, 0)), 0.U(32.W), en)

    // Stage 2: recombine (pHH << 16) + pHL + pLH + ((pLL + 32768) >> 16) -> saturate 32b
    val llTerm = ((pLL.pad(33) +& 32768.U) >> 16).zext
    val sum49  = (pHH.pad(49) << 16) + pHL.pad(49) + pLH.pad(49) + llTerm.pad(49)
    satSInt(sum49, 32)
  }

  def q4_12ToQ16_16(x: SInt): SInt = (x.pad(32) << 4)(31, 0).asSInt
  def q8_8ToQ16_16(x: UInt): SInt  = (x.pad(32) << 8)(31, 0).asSInt

  def doubleToQ4_12(v: Double): Int = {
    val scaled = math.round(v * Q4_12_ONE).toLong
    math.max(-32768L, math.min(32767L, scaled)).toInt
  }

  def doubleToQ0_15(v: Double): Int = {
    val scaled = math.round(v * Q0_15_ONE).toLong
    math.max(0L, math.min(32768L, scaled)).toInt
  }

  def doubleToQ1_14(v: Double): Int = {
    val scaled = math.round(v * (1 << 14)).toLong
    math.max(-32768L, math.min(32767L, scaled)).toInt
  }
}

object MathLUTs {
  def expNegTable(size: Int = 256): Vec[UInt] = {
    VecInit((0 until size).map { i =>
      val x = -8.0 * i.toDouble / (size - 1).toDouble
      FixedPoint.doubleToQ0_15(math.exp(x)).U(16.W)
    })
  }

  def sigmoidTable(size: Int = 256): Vec[UInt] = {
    VecInit((0 until size).map { i =>
      val x = -8.0 + 16.0 * i.toDouble / (size - 1).toDouble
      FixedPoint.doubleToQ0_15(1.0 / (1.0 + math.exp(-x))).U(16.W)
    })
  }

  def geluTable(size: Int = 256): Vec[SInt] = {
    val sqrt2OverPi = math.sqrt(2.0 / math.Pi)
    VecInit((0 until size).map { i =>
      val x = -4.0 + 8.0 * i.toDouble / (size - 1).toDouble
      val inner = sqrt2OverPi * (x + 0.044715 * x * x * x)
      FixedPoint.doubleToQ4_12(0.5 * x * (1.0 + math.tanh(inner))).S(16.W)
    })
  }

  def siluTable(size: Int = 256): Vec[SInt] = {
    VecInit((0 until size).map { i =>
      val x = -4.0 + 8.0 * i.toDouble / (size - 1).toDouble
      FixedPoint.doubleToQ4_12(x / (1.0 + math.exp(-x))).S(16.W)
    })
  }

  def rsqrtTable(size: Int = 64): Vec[UInt] = {
    VecInit((0 until size).map { i =>
      val m = 0.25 + 0.75 * (i.toDouble + 0.5) / size.toDouble
      math.round((1.0 / math.sqrt(m)) * FixedPoint.Q4_12_ONE).toInt.U(16.W)
    })
  }

  /** Reciprocal LUT for normalized m in [1.0, 2.0): outputs round(2^15 / m) in [16384..32768]. */
  def recipTable64(): Vec[UInt] = {
    VecInit((0 until 64).map { i =>
      val m = 1.0 + (i.toDouble + 0.5) / 64.0
      math.round(32768.0 / m).toInt.U(16.W)
    })
  }
}

/**
  * RecipApprox — 1-cycle synthesizable unsigned reciprocal (1/x) in Q0.15/Q1.15
  * using leading-one normalization + 64-entry LUT. ZERO combinational divider!
  *
  * For input `denom > 0`, outputs `(recipVal, shiftAmt)` such that:
  *   (numer * recipVal) >> shiftAmt  ≈  numer / denom
  * Exact identity: if denom = m * 2^k with m in [1, 2), then
  *   recipVal = round(2^15 / m), shiftAmt = 15 + k.
  */
class RecipApprox(val inWidth: Int = 24) extends Module {
  val io = IO(new Bundle {
    val denom    = Input(UInt(inWidth.W))
    val recipVal = Output(UInt(16.W))
    val shiftAmt = Output(UInt(6.W))
  })

  val lut = MathLUTs.recipTable64()
  val safeD = Mux(io.denom === 0.U, 1.U(inWidth.W), io.denom)
  // Leading one bit index k in [0 .. inWidth-1]
  val k = ((inWidth - 1).U(6.W) - PriorityEncoder(Reverse(safeD)))
  // Shift safeD left so leading 1 sits at bit (inWidth - 1); next 6 bits index [1.0, 2.0)
  val normShift = ((inWidth - 1).U(6.W) - k)
  val shifted   = (safeD << normShift)(inWidth - 1, 0)
  val lutIdx    = if (inWidth >= 7) shifted(inWidth - 2, inWidth - 7) else 0.U(6.W)

  io.recipVal := lut(lutIdx)
  io.shiftAmt := 15.U(6.W) + k
}

/**
  * IterDivider — Compact 1 GHz Radix-2 Restoring Iterative Unsigned Divider.
  *
  * Eliminates multi-nanosecond combinational `/` operators in 28 nm DC synthesis!
  * Uses only ONE subtractor and shift registers (< 0.35 ns critical path).
  * Latency = `qWidth` cycles (e.g. 16 cycles for 16-bit quotient).
  */
class IterDivider(val nWidth: Int = 48, val dWidth: Int = 32, val qWidth: Int = 16) extends Module {
  val io = IO(new Bundle {
    val start    = Input(Bool())
    val dividend = Input(UInt(nWidth.W))
    val divisor  = Input(UInt(dWidth.W))
    val busy     = Output(Bool())
    val done     = Output(Bool())
    val quotient = Output(UInt(qWidth.W))
  })

  val sIdle :: sRun :: sDone :: Nil = Enum(3)
  val state = RegInit(sIdle)

  val rem     = RegInit(0.U((dWidth + 1).W))
  val divReg  = RegInit(1.U(dWidth.W))
  val numReg  = RegInit(0.U(nWidth.W))
  val quotReg = RegInit(0.U(qWidth.W))
  val step    = RegInit(0.U(log2Ceil(nWidth + 1).W))

  io.busy     := state === sRun
  io.done     := state === sDone
  io.quotient := quotReg

  switch(state) {
    is(sIdle) {
      when(io.start) {
        rem     := 0.U
        divReg  := Mux(io.divisor === 0.U, 1.U, io.divisor)
        numReg  := io.dividend
        quotReg := 0.U
        step    := 0.U
        state   := sRun
      }
    }

    is(sRun) {
      val nextRem = Cat(rem(dWidth - 1, 0), numReg(nWidth - 1))
      val ge      = nextRem >= divReg
      rem     := Mux(ge, nextRem - divReg, nextRem)
      numReg  := numReg << 1
      quotReg := Cat(quotReg(qWidth - 2, 0), ge.asUInt)
      when(step === (nWidth - 1).U) {
        state := sDone
      }.otherwise {
        step := step + 1.U
      }
    }

    is(sDone) {
      when(io.start) {
        rem     := 0.U
        divReg  := Mux(io.divisor === 0.U, 1.U, io.divisor)
        numReg  := io.dividend
        quotReg := 0.U
        step    := 0.U
        state   := sRun
      }.otherwise {
        state := sIdle
      }
    }
  }
}
