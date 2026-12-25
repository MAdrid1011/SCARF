package scarf.compute

import chisel3._
import chisel3.util._
import scarf.{ScarfParams, FixedPoint}

/**
  * Single signed Q4.12 bilinear interpolation lane (3-stage pipelined).
  *
  * Stage 1: Coordinate split (integer x0, y0 + Q0.8 fractional weights wx0, wx1, wy0, wy1)
  * Stage 2: 4-tap signed register capture
  * Stage 3: Exact signed bilinear FMA:
  *          top    = (wx0 * t00 + wx1 * t01) >> 8
  *          bottom = (wx0 * t10 + wx1 * t11) >> 8
  *          out    = (wy0 * top + wy1 * bottom) >> 8
  */
class BilinearSampler(p: ScarfParams) extends Module {
  val io = IO(new Bundle {
    val enable = Input(Bool())
    val coordX = Input(SInt(16.W)) // Q8.8 signed coordinate
    val coordY = Input(SInt(16.W))
    val tap00  = Input(SInt(p.dataWidth.W)) // Q4.12
    val tap01  = Input(SInt(p.dataWidth.W))
    val tap10  = Input(SInt(p.dataWidth.W))
    val tap11  = Input(SInt(p.dataWidth.W))
    val valid  = Output(Bool())
    val result = Output(SInt(p.dataWidth.W)) // Q4.12
  })

  private val fracBits = p.coordFracBits
  private val oneFrac  = (1 << fracBits).U((fracBits + 1).W)

  // Stage 1: fractional weight extraction
  val fx  = io.coordX(fracBits - 1, 0)
  val fy  = io.coordY(fracBits - 1, 0)
  val wx1 = fx.zext                                // [0..255]
  val wx0 = (oneFrac - fx).zext                    // [1..256]
  val wy1 = fy.zext
  val wy0 = (oneFrac - fy).zext

  // Stage 2: register taps and weights
  val t00Reg = RegNext(io.tap00, 0.S)
  val t01Reg = RegNext(io.tap01, 0.S)
  val t10Reg = RegNext(io.tap10, 0.S)
  val t11Reg = RegNext(io.tap11, 0.S)
  val wx0Reg = RegNext(wx0, 0.S)
  val wx1Reg = RegNext(wx1, 0.S)
  val wy0Reg = RegNext(wy0, 0.S)
  val wy1Reg = RegNext(wy1, 0.S)
  val v1     = RegNext(io.enable, false.B)

  // Stage 3: horizontal interpolation + vertical interpolation (signed exact)
  val topSum    = (wx0Reg * t00Reg +& wx1Reg * t01Reg + (1 << (fracBits - 1)).S) >> fracBits
  val botSum    = (wx0Reg * t10Reg +& wx1Reg * t11Reg + (1 << (fracBits - 1)).S) >> fracBits
  val topReg    = RegNext(FixedPoint.satSInt(topSum, 16), 0.S)
  val botReg    = RegNext(FixedPoint.satSInt(botSum, 16), 0.S)
  val wy0Reg2   = RegNext(wy0Reg, 0.S)
  val wy1Reg2   = RegNext(wy1Reg, 0.S)
  val v2        = RegNext(v1, false.B)

  val interp    = (wy0Reg2 * topReg +& wy1Reg2 * botReg + (1 << (fracBits - 1)).S) >> fracBits
  val resultReg = RegNext(FixedPoint.satSInt(interp, 16), 0.S)
  val v3        = RegNext(v2, false.B)

  io.result := resultReg
  io.valid  := v3
}

/**
  * BilinearUnit — 32-channel parallel pipelined cross-view bilinear sampler.
  *
  * For a C-channel feature vector, processes ceil(C / 32) stripes per candidate
  * (e.g., 128 channels = 4 cycles/candidate, fully pipelined across candidates).
  */
class BilinearUnit(p: ScarfParams) extends Module {
  val numCh = p.bilinearChannels

  val io = IO(new Bundle {
    val enable  = Input(Bool())
    val coordX  = Input(SInt(16.W))
    val coordY  = Input(SInt(16.W))
    val taps00  = Input(Vec(numCh, SInt(p.dataWidth.W)))
    val taps01  = Input(Vec(numCh, SInt(p.dataWidth.W)))
    val taps10  = Input(Vec(numCh, SInt(p.dataWidth.W)))
    val taps11  = Input(Vec(numCh, SInt(p.dataWidth.W)))
    val valid   = Output(Bool())
    val results = Output(Vec(numCh, SInt(p.dataWidth.W)))
  })

  val samplers = Seq.fill(numCh)(Module(new BilinearSampler(p)))
  for (i <- 0 until numCh) {
    samplers(i).io.enable := io.enable
    samplers(i).io.coordX := io.coordX
    samplers(i).io.coordY := io.coordY
    samplers(i).io.tap00  := io.taps00(i)
    samplers(i).io.tap01  := io.taps01(i)
    samplers(i).io.tap10  := io.taps10(i)
    samplers(i).io.tap11  := io.taps11(i)
    io.results(i)         := samplers(i).io.result
  }
  io.valid := samplers.head.io.valid
}
