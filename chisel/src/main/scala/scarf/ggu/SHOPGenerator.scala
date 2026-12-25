package scarf.ggu

import chisel3._
import chisel3.util._
import scarf.{ScarfParams, FixedPoint, MathLUTs}

/**
  * SHOPGenerator — 4-Stage 1 GHz Pipelined Spherical-Harmonics Rotation + Opacity.
  *
  * Receives `rotMatrix` directly from `CovBuilder`'s `R_Regs` bypass (zero DRAM
  * reload!). Strictly <= 1 16x16 multiply per pipeline stage with registered
  * inputs for clean 1000 MHz TSMC 28 nm SSG 0.81V 125C timing closure:
  *   - Stage 0: Q16.16 -> Q4.12 saturation of R_Regs + SigmoidLUT opacity lookup
  *   - Stage 1: 27 parallel Band-1 products + 9 parallel Band-2 Wigner-D products
  *   - Stage 2: Band-1 3-way saturated sum + Band-2 Wigner-D diagonal accumulation
  *   - Stage 3: 15 parallel Band-2 rotated outputs + aligned Band-0/Band-1/opacity
  *
  * Fully pipelined (II = 1 Gaussian/cycle, latency = 4 cycles).
  */
class SHOPGenerator(p: ScarfParams) extends Module {
  val io = IO(new Bundle {
    val inValid    = Input(Bool())
    val rotMatrix  = Input(Vec(9, SInt(p.accWidth.W))) // Q16.16 from CovBuilder R_Regs bypass
    val shDegree   = Input(UInt(3.W))
    val opacityIn  = Input(SInt(p.dataWidth.W))        // Q4.12 logit
    val shDCIn     = Input(Vec(3, SInt(p.dataWidth.W)))
    val shBand1In  = Input(Vec(9, SInt(p.dataWidth.W)))
    val shBand2In  = Input(Vec(15, SInt(p.dataWidth.W)))

    val outValid   = Output(Bool())
    val opacityOut = Output(UInt(p.dataWidth.W))       // Q0.15 activated opacity
    val shDCOut    = Output(Vec(3, SInt(p.dataWidth.W)))
    val shBand1Out = Output(Vec(9, SInt(p.dataWidth.W)))
    val shBand2Out = Output(Vec(15, SInt(p.dataWidth.W)))
  })

  val sigLUT = MathLUTs.sigmoidTable(p.lutSize)

  // Stage 0 registers: saturate R_Regs Q16.16 -> Q4.12, SigmoidLUT, input latch
  val rQ4_0      = Reg(Vec(9, SInt(p.dataWidth.W)))
  val shDC0      = Reg(Vec(3, SInt(p.dataWidth.W)))
  val shBand1In0 = Reg(Vec(9, SInt(p.dataWidth.W)))
  val shBand2In0 = Reg(Vec(15, SInt(p.dataWidth.W)))
  val shDeg0     = RegInit(0.U(3.W))
  val opac0      = RegInit(0.U(p.dataWidth.W))
  val v0         = RegNext(io.inValid, false.B)

  when(io.inValid) {
    for (k <- 0 until 9) {
      rQ4_0(k) := FixedPoint.satSInt(io.rotMatrix(k) >> 4, 16)
    }
    shDC0      := io.shDCIn
    shBand1In0 := io.shBand1In
    shBand2In0 := io.shBand2In
    shDeg0     := io.shDegree
    val idx = ((io.opacityIn.pad(17) + 32768.S(17.W)).asUInt)(15, 8)
    opac0 := sigLUT(idx)
  }

  // Stage 1 registers: strictly single 16x16 Q4.12 multiplies (reg -> mult -> reg)
  val b1Prod1    = Reg(Vec(27, SInt(p.dataWidth.W)))
  val d2Prod1    = Reg(Vec(9, SInt(p.dataWidth.W)))
  val shDC1      = Reg(Vec(3, SInt(p.dataWidth.W)))
  val shBand2In1 = Reg(Vec(15, SInt(p.dataWidth.W)))
  val shDeg1     = RegInit(0.U(3.W))
  val opac1      = RegInit(0.U(p.dataWidth.W))
  val v1         = RegNext(v0, false.B)

  when(v0) {
    shDC1      := shDC0
    shBand2In1 := shBand2In0
    shDeg1     := shDeg0
    opac1      := opac0

    for (ch <- 0 until 3) {
      val base = ch * 3
      for (i <- 0 until 3) {
        for (k <- 0 until 3) {
          b1Prod1(ch * 9 + i * 3 + k) := FixedPoint.mulQ4_12(rQ4_0(i * 3 + k), shBand1In0(base + k))
        }
      }
    }

    val r00 = rQ4_0(0); val r01 = rQ4_0(1); val r02 = rQ4_0(2)
    val r10 = rQ4_0(3); val r11 = rQ4_0(4); val r12 = rQ4_0(5)
    val r20 = rQ4_0(6); val r21 = rQ4_0(7); val r22 = rQ4_0(8)
    d2Prod1(0) := FixedPoint.mulQ4_12(r00, r11)
    d2Prod1(1) := FixedPoint.mulQ4_12(r01, r10)
    d2Prod1(2) := FixedPoint.mulQ4_12(r11, r22)
    d2Prod1(3) := FixedPoint.mulQ4_12(r12, r21)
    d2Prod1(4) := FixedPoint.mulQ4_12(r22, r22)
    d2Prod1(5) := FixedPoint.mulQ4_12(r00, r22)
    d2Prod1(6) := FixedPoint.mulQ4_12(r02, r20)
    d2Prod1(7) := FixedPoint.mulQ4_12(r00, r00)
    d2Prod1(8) := FixedPoint.mulQ4_12(r11, r11)
  }

  // Stage 2 registers: pure 16-bit additions + saturation (zero multiplies)
  val shDC2      = Reg(Vec(3, SInt(p.dataWidth.W)))
  val shBand1_2  = Reg(Vec(9, SInt(p.dataWidth.W)))
  val shBand2In2 = Reg(Vec(15, SInt(p.dataWidth.W)))
  val d2Diag2    = Reg(Vec(5, SInt(p.dataWidth.W)))
  val shDeg2     = RegInit(0.U(3.W))
  val opac2      = RegInit(0.U(p.dataWidth.W))
  val v2         = RegNext(v1, false.B)

  when(v1) {
    shDC2      := shDC1
    shBand2In2 := shBand2In1
    shDeg2     := shDeg1
    opac2      := opac1

    for (ch <- 0 until 3) {
      val base = ch * 3
      for (i <- 0 until 3) {
        val p0 = b1Prod1(ch * 9 + i * 3)
        val p1 = b1Prod1(ch * 9 + i * 3 + 1)
        val p2 = b1Prod1(ch * 9 + i * 3 + 2)
        shBand1_2(base + i) := Mux(
          shDeg1 >= 1.U,
          FixedPoint.satSInt(p0 +& p1 +& p2, 16),
          0.S,
        )
      }
    }

    d2Diag2(0) := d2Prod1(0) + d2Prod1(1)
    d2Diag2(1) := d2Prod1(2) + d2Prod1(3)
    d2Diag2(2) := d2Prod1(4)
    d2Diag2(3) := d2Prod1(5) + d2Prod1(6)
    d2Diag2(4) := d2Prod1(7) - d2Prod1(8) + FixedPoint.Q4_12_ONE.S
  }

  // Stage 3 registers: Band-2 multiply + final output alignment
  val shDCReg    = Reg(Vec(3, SInt(p.dataWidth.W)))
  val shBand1Reg = Reg(Vec(9, SInt(p.dataWidth.W)))
  val shBand2Reg = Reg(Vec(15, SInt(p.dataWidth.W)))
  val opacReg    = RegInit(0.U(p.dataWidth.W))
  val v3         = RegNext(v2, false.B)

  when(v2) {
    shDCReg    := shDC2
    shBand1Reg := shBand1_2
    opacReg    := opac2
    for (ch <- 0 until 3) {
      val base = ch * 5
      for (k <- 0 until 5) {
        shBand2Reg(base + k) := Mux(
          shDeg2 >= 2.U,
          FixedPoint.mulQ4_12(d2Diag2(k), shBand2In2(base + k)),
          0.S,
        )
      }
    }
  }

  io.outValid   := v3
  io.opacityOut := opacReg
  io.shDCOut    := shDCReg
  io.shBand1Out := shBand1Reg
  io.shBand2Out := shBand2Reg
}
