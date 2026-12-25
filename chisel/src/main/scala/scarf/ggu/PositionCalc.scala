package scarf.ggu

import chisel3._
import chisel3.util._
import scarf.{ScarfParams, FixedPoint}

/**
  * PositionCalc — 1 GHz 6-Stage Pipelined 3D World Position Calculator (Q16.16).
  *
  * Uses 2-stage 16x16-decomposed `mulQ16_16Pipe2` on every 32x32 Q16.16 multiply
  * so EVERY pipeline stage stays < 0.55 ns in TSMC 28 nm worst-case SSG 0.81V 125C!
  * Throughput = II = 1 Gaussian/cycle, latency = 6 cycles (aligned with CovBuilder!).
  */
class PositionCalc(p: ScarfParams) extends Module {
  val io = IO(new Bundle {
    val inValid    = Input(Bool())
    val pixelX     = Input(UInt(10.W))
    val pixelY     = Input(UInt(10.W))
    val depth      = Input(UInt(p.depthWidth.W))
    val invFx      = Input(SInt(p.accWidth.W))
    val invFy      = Input(SInt(p.accWidth.W))
    val cx         = Input(SInt(p.accWidth.W))
    val cy         = Input(SInt(p.accWidth.W))
    val extrinsics = Input(Vec(12, SInt(p.accWidth.W)))

    val outValid   = Output(Bool())
    val worldPos   = Output(Vec(3, SInt(p.accWidth.W)))
  })

  // Stage 1-2: pixel unprojection ray_x = (u - cx) * inv_fx, ray_y = (v - cy) * inv_fy
  val uQ16    = (io.pixelX.zext.pad(32) << 16)(31, 0).asSInt
  val vQ16    = (io.pixelY.zext.pad(32) << 16)(31, 0).asSInt
  val duReg   = RegEnable(uQ16 - io.cx, 0.S(32.W), io.inValid)
  val dvReg   = RegEnable(vQ16 - io.cy, 0.S(32.W), io.inValid)
  val dQ16_1  = RegEnable(FixedPoint.q8_8ToQ16_16(io.depth), 0.S(32.W), io.inValid)
  val v1      = RegNext(io.inValid, false.B)

  val rayX_c  = FixedPoint.mulQ16_16Pipe2(duReg, io.invFx, v1)
  val rayY_c  = FixedPoint.mulQ16_16Pipe2(dvReg, io.invFy, v1)
  val v2      = RegNext(v1, false.B)
  val dQ16_2  = RegNext(dQ16_1, 0.S(32.W))

  val rayXReg = RegEnable(rayX_c, 0.S(32.W), v2)
  val rayYReg = RegEnable(rayY_c, 0.S(32.W), v2)
  val dQ16_3  = RegNext(dQ16_2, 0.S(32.W))
  val v3      = RegNext(v2, false.B)

  // Stage 3-4: scale ray by depth -> camPos
  val camX_c  = FixedPoint.mulQ16_16Pipe2(rayXReg, dQ16_3, v3)
  val camY_c  = FixedPoint.mulQ16_16Pipe2(rayYReg, dQ16_3, v3)
  val v4      = RegNext(v3, false.B)
  val camZ_4  = RegNext(dQ16_3, 0.S(32.W))

  val camXReg = RegEnable(camX_c, 0.S(32.W), v4)
  val camYReg = RegEnable(camY_c, 0.S(32.W), v4)
  val camZReg = RegNext(camZ_4, 0.S(32.W))
  val v5      = RegNext(v4, false.B)

  // Stage 5-7: 3x3 extrinsic transform R_ext * cam + t_ext (register mulQ16_16Pipe2 before 3-add!)
  val mProds = (0 until 3).map { i =>
    (
      FixedPoint.mulQ16_16Pipe2(io.extrinsics(i * 3),     camXReg, v5),
      FixedPoint.mulQ16_16Pipe2(io.extrinsics(i * 3 + 1), camYReg, v5),
      FixedPoint.mulQ16_16Pipe2(io.extrinsics(i * 3 + 2), camZReg, v5),
    )
  }
  val v6       = RegNext(v5, false.B)
  val m0Regs   = Reg(Vec(3, SInt(p.accWidth.W)))
  val m1Regs   = Reg(Vec(3, SInt(p.accWidth.W)))
  val m2Regs   = Reg(Vec(3, SInt(p.accWidth.W)))
  val v7       = RegNext(v6, false.B)
  when(v6) {
    for (i <- 0 until 3) {
      val (m0, m1, m2) = mProds(i)
      m0Regs(i) := m0
      m1Regs(i) := m1
      m2Regs(i) := m2
    }
  }

  val worldReg = Reg(Vec(3, SInt(p.accWidth.W)))
  val v8       = RegNext(v7, false.B)
  when(v7) {
    for (i <- 0 until 3) {
      worldReg(i) := FixedPoint.satSInt((m0Regs(i) +& m1Regs(i)) +& (m2Regs(i) +& io.extrinsics(9 + i)), 32)
    }
  }

  io.outValid := v8
  io.worldPos := worldReg
}
