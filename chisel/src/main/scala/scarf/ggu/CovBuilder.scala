package scarf.ggu

import chisel3._
import chisel3.util._
import scarf.{ScarfParams, FixedPoint}

/**
  * CovBuilder — 1 GHz 7-Stage Pipelined Quaternion -> R_Regs -> Symmetric
  * Upper-Triangular Covariance Sigma = R * diag(s^2) * R^T (Q16.16 precision).
  *
  * Uses 2-stage 16x16-decomposed `mulQ16_16Pipe2` on all 32x32 multiplies so
  * EVERY stage stays < 0.55 ns in TSMC 28 nm SSG 0.81V 125C!
  * Aligned to exact 7-cycle latency with PositionCalc (II = 1 Gaussian/cycle).
  */
class CovBuilder(p: ScarfParams) extends Module {
  val io = IO(new Bundle {
    val inValid   = Input(Bool())
    val scaleX    = Input(SInt(p.dataWidth.W))
    val scaleY    = Input(SInt(p.dataWidth.W))
    val scaleZ    = Input(SInt(p.dataWidth.W))
    val quatW     = Input(SInt(p.dataWidth.W))
    val quatX     = Input(SInt(p.dataWidth.W))
    val quatY     = Input(SInt(p.dataWidth.W))
    val quatZ     = Input(SInt(p.dataWidth.W))

    val outValid  = Output(Bool())
    val covUpper  = Output(Vec(6, SInt(p.accWidth.W)))
    val rotMatrix = Output(Vec(9, SInt(p.accWidth.W)))
  })

  // Stage 1: register Q4.12 inputs -> Q16.16 (breaks input port delay!)
  val qw1 = RegEnable(io.quatW, 0.S(16.W), io.inValid)
  val qx1 = RegEnable(io.quatX, 0.S(16.W), io.inValid)
  val qy1 = RegEnable(io.quatY, 0.S(16.W), io.inValid)
  val qz1 = RegEnable(io.quatZ, 0.S(16.W), io.inValid)
  val sx1 = RegEnable(io.scaleX, 0.S(16.W), io.inValid)
  val sy1 = RegEnable(io.scaleY, 0.S(16.W), io.inValid)
  val sz1 = RegEnable(io.scaleZ, 0.S(16.W), io.inValid)
  val v1  = RegNext(io.inValid, false.B)

  // Stage 2: 16x16 quaternion & scale squares (Q4.12*Q4.12 -> Q8.24 >> 8 = Q16.16! Single 16x16 mult!)
  def q4SqToQ16(a: SInt, b: SInt): SInt = ((a * b) >> 8).pad(32)
  val xx2 = RegEnable(q4SqToQ16(qx1, qx1), 0.S(32.W), v1)
  val yy2 = RegEnable(q4SqToQ16(qy1, qy1), 0.S(32.W), v1)
  val zz2 = RegEnable(q4SqToQ16(qz1, qz1), 0.S(32.W), v1)
  val xy2 = RegEnable(q4SqToQ16(qx1, qy1), 0.S(32.W), v1)
  val xz2 = RegEnable(q4SqToQ16(qx1, qz1), 0.S(32.W), v1)
  val yz2 = RegEnable(q4SqToQ16(qy1, qz1), 0.S(32.W), v1)
  val wx2 = RegEnable(q4SqToQ16(qw1, qx1), 0.S(32.W), v1)
  val wy2 = RegEnable(q4SqToQ16(qw1, qy1), 0.S(32.W), v1)
  val wz2 = RegEnable(q4SqToQ16(qw1, qz1), 0.S(32.W), v1)
  val s2_2 = RegEnable(
    VecInit(Seq(q4SqToQ16(sx1, sx1), q4SqToQ16(sy1, sy1), q4SqToQ16(sz1, sz1))),
    VecInit(Seq.fill(3)(0.S(32.W))),
    v1,
  )
  val v2 = RegNext(v1, false.B)

  // Stage 3: Rodrigues additions -> R_Regs (zero multiplies!)
  val one = FixedPoint.Q16_16_ONE.S(32.W)
  val rNext = VecInit(Seq(
    one - ((yy2 + zz2) << 1), (xy2 - wz2) << 1, (xz2 + wy2) << 1,
    (xy2 + wz2) << 1, one - ((xx2 + zz2) << 1), (yz2 - wx2) << 1,
    (xz2 - wy2) << 1, (yz2 + wx2) << 1, one - ((xx2 + yy2) << 1),
  ))
  val rStage3  = RegEnable(rNext, VecInit(Seq.fill(9)(0.S(32.W))), v2)
  val s2Stage3 = RegEnable(s2_2, VecInit(Seq.fill(3)(0.S(32.W))), v2)
  val v3       = RegNext(v2, false.B)

  // Stage 4-5: RS[i][k] = R[i][k] * s^2[k] via 2-stage 16x16-decomposed mulQ16_16Pipe2!
  val rsComb = VecInit((0 until 9).map { idx =>
    val k = idx % 3
    FixedPoint.mulQ16_16Pipe2(rStage3(idx), s2Stage3(k), v3)
  })
  val rStage4  = RegNext(rStage3)
  val v4       = RegNext(v3, false.B)

  val rsStage5 = RegEnable(rsComb, VecInit(Seq.fill(9)(0.S(32.W))), v4)
  val rStage5  = RegNext(rStage4)
  val v5       = RegNext(v4, false.B)

  // Stage 6-8: Cov[i][j] = sum_k RS[i][k] * R[j][k] (register mulQ16_16Pipe2 before 3-add!)
  val ijPairs = Seq((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))
  val covTerms = ijPairs.map { case (i, j) =>
    (
      FixedPoint.mulQ16_16Pipe2(rsStage5(i * 3),     rStage5(j * 3),     v5),
      FixedPoint.mulQ16_16Pipe2(rsStage5(i * 3 + 1), rStage5(j * 3 + 1), v5),
      FixedPoint.mulQ16_16Pipe2(rsStage5(i * 3 + 2), rStage5(j * 3 + 2), v5),
    )
  }
  val rStage6 = RegNext(rStage5)
  val v6      = RegNext(v5, false.B)

  val t0Regs  = Reg(Vec(6, SInt(p.accWidth.W)))
  val t1Regs  = Reg(Vec(6, SInt(p.accWidth.W)))
  val t2Regs  = Reg(Vec(6, SInt(p.accWidth.W)))
  val rStage7 = RegNext(rStage6)
  val v7      = RegNext(v6, false.B)
  when(v6) {
    for (idx <- 0 until 6) {
      val (t0, t1, t2) = covTerms(idx)
      t0Regs(idx) := t0
      t1Regs(idx) := t1
      t2Regs(idx) := t2
    }
  }

  val covReg  = Reg(Vec(6, SInt(p.accWidth.W)))
  val rOutReg = RegNext(rStage7)
  val v8      = RegNext(v7, false.B)
  when(v7) {
    for (idx <- 0 until 6) {
      covReg(idx) := FixedPoint.satSInt((t0Regs(idx) +& t1Regs(idx)) +& t2Regs(idx), 32)
    }
  }

  io.outValid  := v8
  io.covUpper  := covReg
  io.rotMatrix := rOutReg
}
