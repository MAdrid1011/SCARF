package scarf.compute

import chisel3._
import chisel3.util._
import scarf.{ScarfParams, ActType, MathLUTs}

/**
  * ActivationLane — Single deduplicated Q4.12 activation lane (ReLU/GELU/SiLU/Sigmoid).
  * Deduplicated cleanly by CIRCT firtool for compact Verilog and 28 nm DC synthesis.
  */
class ActivationLane(p: ScarfParams) extends Module {
  val io = IO(new Bundle {
    val actType = Input(ActType())
    val in      = Input(SInt(p.dataWidth.W))
    val out     = Output(SInt(p.dataWidth.W))
  })

  val geluLUT = MathLUTs.geluTable(p.lutSize)
  val siluLUT = MathLUTs.siluTable(p.lutSize)
  val sigLUT  = MathLUTs.sigmoidTable(p.lutSize)

  val x = io.in
  val lo = (-16384).S(17.W)
  val hi = 16383.S(17.W)
  val xExt = x.pad(17)
  val clamped = Mux(xExt < lo, lo, Mux(xExt > hi, hi, xExt))
  val i4 = (clamped + 16384.S(17.W)).asUInt(14, 7)
  val i8 = (xExt + 32768.S(17.W)).asUInt(15, 8)

  val reluVal = Mux(x < 0.S, 0.S, x)
  val geluVal = Mux(x >= 16384.S, x, Mux(x <= (-16384).S, 0.S, geluLUT(i4)))
  val siluVal = Mux(x >= 16384.S, x, Mux(x <= (-16384).S, 0.S, siluLUT(i4)))
  val sigVal  = (sigLUT(i8) >> 3).zext.asSInt

  io.out := MuxLookup(io.actType.asUInt, x)(Seq(
    ActType.aNone.asUInt    -> x,
    ActType.aReLU.asUInt    -> reluVal,
    ActType.aGELU.asUInt    -> geluVal,
    ActType.aSiLU.asUInt    -> siluVal,
    ActType.aSigmoid.asUInt -> sigVal,
  ))
}

/**
  * ActivationUnit — Parallel element-wise non-linear activation pipeline.
  */
class ActivationUnit(p: ScarfParams, val lanes: Int = 16) extends Module {
  val io = IO(new Bundle {
    val inValid  = Input(Bool())
    val actType  = Input(ActType())
    val dataIn   = Input(Vec(lanes, SInt(p.dataWidth.W)))
    val outValid = Output(Bool())
    val dataOut  = Output(Vec(lanes, SInt(p.dataWidth.W)))
  })

  val units    = Seq.fill(lanes)(Module(new ActivationLane(p)))
  val outReg   = Reg(Vec(lanes, SInt(p.dataWidth.W)))
  val validReg = RegNext(io.inValid, false.B)

  for (i <- 0 until lanes) {
    units(i).io.actType := io.actType
    units(i).io.in      := io.dataIn(i)
    when(io.inValid) {
      outReg(i) := units(i).io.out
    }
  }

  io.outValid := validReg
  io.dataOut  := outReg
}
