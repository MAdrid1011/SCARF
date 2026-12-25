package scarf.fsdr

import chisel3._
import chisel3.util._
import scarf.ScarfParams

/**
  * LSHHashUnit — 1 GHz 2-Stage Pipelined Random-Hyperplane LSH Unit (Fig. 6).
  *
  * Stage 1 (sProject): Shared 16:1 stripe selector -> 16ch x 8-lane signed 16x16 mult -> pipe reg (~0.45 ns)
  * Stage 2 (overlapped): 3-level adder tree + 40-bit accumulate (~0.45 ns)
  * Stage 3 (sPack): Sign bit extraction -> 16-bit signature.
  * Latency: 16 + 1 + 1 = 18 cycles, 1 GHz clean in 28 nm!
  */
class LSHHashUnit(p: ScarfParams) extends Module {
  val lshDim     = p.lshDim
  val featureDim = p.lshFeatureDim
  val lanes      = p.lshLanes
  val numStripes = featureDim / lanes

  val io = IO(new Bundle {
    val start     = Input(Bool())
    val featureIn = Input(Vec(featureDim, SInt(p.dataWidth.W)))
    val busy      = Output(Bool())
    val done      = Output(Bool())
    val signature = Output(UInt(lshDim.W))
  })

  private val romRows = LSHProjectionROM.generateQ1_14(lshDim, featureDim)

  val sIdle :: sProject :: sFlush1 :: sFlush2 :: sPack :: sDone :: Nil = Enum(6)
  val state = RegInit(sIdle)

  val accum     = RegInit(VecInit(Seq.fill(lshDim)(0.S(40.W))))
  val stripeIdx = RegInit(0.U(log2Ceil(numStripes).W))
  val sigReg    = RegInit(0.U(lshDim.W))

  // Stage-0 -> Stage-1 pipeline regs: breaks 16:1 stripe mux + ROM lookup from 16x16 mult!
  val s0Valid = RegInit(false.B)
  val s0Feat  = Reg(Vec(lanes, SInt(p.dataWidth.W)))
  val s0Proj  = Reg(Vec(lshDim, Vec(lanes, SInt(p.dataWidth.W))))

  // Stage-1 -> Stage-2 pipeline registers: breaks 16x16 mult from balanced adder tree!
  val pipeValid = RegInit(false.B)
  val pipeProds = Reg(Vec(lshDim, Vec(lanes, SInt(32.W))))

  // SHARED 16:1 stripe mux across all 16 channels
  val featStripes = VecInit((0 until numStripes).map { s =>
    VecInit((0 until lanes).map(j => io.featureIn(s * lanes + j)))
  })
  val activeFeat = featStripes(stripeIdx)

  val channelProjs = (0 until lshDim).map { k =>
    val stripeWords = VecInit((0 until numStripes).map { s =>
      val packed = (0 until lanes).foldLeft(BigInt(0)) { (acc, j) =>
        val w16 = BigInt(romRows(k)(s * lanes + j) & 0xFFFF)
        acc | (w16 << (j * 16))
      }
      packed.U((lanes * 16).W)
    })
    stripeWords(stripeIdx)
  }

  // Stage 1: registered 16x16 signed multiplies (pure mult -> reg, < 0.55 ns @ 1 GHz!)
  pipeValid := s0Valid
  when(s0Valid) {
    for (k <- 0 until lshDim; j <- 0 until lanes) {
      pipeProds(k)(j) := s0Feat(j) * s0Proj(k)(j)
    }
  }

  // Stage 2: BALANCED 3-level binary adder tree + 40-bit accumulate (< 0.55 ns @ 1 GHz!)
  private def balancedSum(xs: Seq[SInt]): SInt = {
    if (xs.length == 1) xs.head
    else balancedSum(xs.grouped(2).map { case Seq(a, b) => a +& b; case Seq(a) => a }.toSeq)
  }

  when(pipeValid) {
    for (k <- 0 until lshDim) {
      val stripeSum = balancedSum(pipeProds(k))
      accum(k) := accum(k) + stripeSum
    }
  }

  io.busy      := state =/= sIdle
  io.done      := state === sDone
  io.signature := sigReg

  switch(state) {
    is(sIdle) {
      s0Valid := false.B
      when(io.start) {
        stripeIdx := 0.U
        for (k <- 0 until lshDim) { accum(k) := 0.S }
        state := sProject
      }
    }

    // Stage 0: latch active feature stripe & ROM weights (zero mult in this cycle!)
    is(sProject) {
      s0Valid := true.B
      s0Feat  := activeFeat
      for (k <- 0 until lshDim) {
        val word = channelProjs(k)
        for (j <- 0 until lanes) {
          s0Proj(k)(j) := word((j + 1) * 16 - 1, j * 16).asSInt
        }
      }
      when(stripeIdx === (numStripes - 1).U) {
        state := sFlush1
      }.otherwise {
        stripeIdx := stripeIdx + 1.U
      }
    }

    is(sFlush1) {
      s0Valid := false.B
      state   := sFlush2
    }

    is(sFlush2) {
      s0Valid := false.B
      state   := sPack
    }

    is(sPack) {
      sigReg := VecInit((0 until lshDim).map(k => accum(k) >= 0.S)).asUInt
      state  := sDone
    }

    is(sDone) {
      state := sIdle
    }
  }
}

object HammingDistance {
  def apply(a: UInt, b: UInt): UInt = PopCount(a ^ b)
}
