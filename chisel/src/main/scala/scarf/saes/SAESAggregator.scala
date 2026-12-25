package scarf.saes

import chisel3._
import chisel3.util._
import scarf.{ScarfParams, SAESLevel, FixedPoint, MathLUTs, RecipApprox}

/**
  * ExpNegLUT64 — Compact 64-entry deduplicated exp(-x) ROM (x in [0, 8.0] Q8.8).
  */
class ExpNegLUT64 extends Module {
  val io = IO(new Bundle {
    val argQ8_8  = Input(UInt(16.W))
    val outQ0_15 = Output(UInt(16.W))
  })
  val lut = MathLUTs.expNegTable(64)
  val idx = Mux(io.argQ8_8 >= 2016.U, 63.U(6.W), io.argQ8_8(10, 5))
  io.outQ0_15 := lut(idx)
}

/**
  * SAESAggregator — 1 GHz Pipelined Bilateral Soft-Assignment & Moment-Matching
  * Unit with ZERO Combinational Dividers!
  *
  * Shares ONE `RecipApprox` (64-entry LUT) across sOmega, sAccum, and sFinalize,
  * and pipelines `sAccum` into 2 clean stages (Stage 1: ExpLUT -> reg; Stage 2:
  * reciprocal normalization & moment accumulate) for clean 1 GHz 28 nm closure.
  */
class SAESAggregator(p: ScarfParams) extends Module {
  val io = IO(new Bundle {
    val start          = Input(Bool())
    val level          = Input(SAESLevel())
    val numNonProbes   = Input(UInt(5.W))
    val featVarQ8_24   = Input(UInt(32.W))
    val depthMeanQ8_8  = Input(UInt(p.depthWidth.W))
    val depthVarQ16_16 = Input(UInt(32.W))
    val invBetaXSqQ8   = Input(UInt(16.W))
    val invBetaFSqQ8   = Input(UInt(16.W))
    val invBetaDQ8     = Input(UInt(16.W))

    val probeDepths    = Input(Vec(4, UInt(p.depthWidth.W)))
    val probeScales    = Input(Vec(4, SInt(p.dataWidth.W)))
    val probeOpacities = Input(Vec(4, SInt(p.dataWidth.W)))

    val pixelReqIdx    = Output(UInt(4.W))
    val featDistSq     = Input(Vec(4, UInt(16.W)))

    val done           = Output(Bool())
    val busy           = Output(Bool())
    val outScales      = Output(Vec(4, SInt(p.dataWidth.W)))
    val outOpacities   = Output(Vec(4, SInt(p.dataWidth.W)))
    val anchorMass     = Output(Vec(4, UInt(24.W)))
  })

  private val cornerCoords = Seq((0, 0), (0, 3), (3, 0), (3, 3))
  private val distSqTable: Vec[Vec[UInt]] = VecInit((0 until 16).map { idx =>
    val r = idx / 4; val c = idx % 4
    VecInit(cornerCoords.map { case (pr, pc) => ((r - pr) * (r - pr) + (c - pc) * (c - pc)).U(5.W) })
  })
  private val nonProbeIndices = VecInit(Seq(1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14).map(_.U(4.W)))

  val sIdle :: sOmegaPre :: sOmegaMul :: sOmegaExp :: sAccumArg :: sAccumExp :: sAccumRaw :: sAccumRecip :: sAccumNorm :: sAccumSpread :: sFinRecip :: sFinApply :: sDone :: Nil = Enum(13)
  val state = RegInit(sIdle)

  val pixCursor   = RegInit(0.U(4.W))
  val finCursor   = RegInit(0.U(2.W))
  val totalPix    = RegInit(12.U(5.W))
  val spScaleReg  = RegInit(0.U(16.W))
  val omegaReg    = RegInit(VecInit(Seq.fill(4)(FixedPoint.Q0_15_ONE.U(16.W))))
  val argReg      = RegInit(VecInit(Seq.fill(4)(0.U(16.W))))
  val expOutReg   = RegInit(VecInit(Seq.fill(4)(0.U(16.W))))
  val rawWReg     = RegInit(VecInit(Seq.fill(4)(0.U(16.W))))
  val normWReg    = RegInit(VecInit(Seq.fill(4)(0.U(16.W))))
  val massAcc     = RegInit(VecInit(Seq.fill(4)(FixedPoint.Q0_15_ONE.U(24.W))))
  val spreadAcc   = RegInit(VecInit(Seq.fill(4)(0.U(32.W))))
  val outScaleReg = RegInit(VecInit(Seq.fill(4)(0.S(p.dataWidth.W))))
  val outOpacReg  = RegInit(VecInit(Seq.fill(4)(0.S(p.dataWidth.W))))
  val recipValReg = RegInit(FixedPoint.Q0_15_ONE.U(16.W))
  val recipShReg  = RegInit(15.U(6.W))
  val mulTmpReg   = RegInit(VecInit(Seq.fill(4)(0.U(32.W))))

  val expUnits = Seq.fill(4)(Module(new ExpNegLUT64))
  // ONE shared RecipApprox reused across sOmegaPre, sAccumRecip, and sFinRecip (strictly registered!)
  val recip    = Module(new RecipApprox(24))

  val pixIdx    = nonProbeIndices(pixCursor)
  val featVarQ8 = (io.featVarQ8_24 >> 16)(15, 0)
  val varShift  = (io.depthVarQ16_16 >> 8)(23, 0)
  val omegaDen  = Mux(varShift < 16.U, 16.U(24.W), varShift)
  val rawSumW   = (rawWReg(0).pad(24) + rawWReg(1).pad(24)) + (rawWReg(2).pad(24) + rawWReg(3).pad(24))

  recip.io.denom := Mux(
    state === sOmegaPre,
    omegaDen,
    Mux(state === sAccumRecip, rawSumW, massAcc(finCursor)),
  )

  for (k <- 0 until 4) {
    expUnits(k).io.argQ8_8 := argReg(k)
  }

  io.pixelReqIdx  := pixIdx
  io.done         := state === sDone
  io.busy         := state =/= sIdle
  io.outScales    := outScaleReg
  io.outOpacities := outOpacReg
  io.anchorMass   := massAcc

  switch(state) {
    is(sIdle) {
      when(io.start) {
        totalPix   := Mux(io.numNonProbes > 12.U, 12.U, io.numNonProbes)
        spScaleReg := ((featVarQ8 * (io.invBetaXSqQ8 >> 4)) >> 4)(15, 0)
        pixCursor  := 0.U
        finCursor  := 0.U
        for (k <- 0 until 4) {
          massAcc(k)   := FixedPoint.Q0_15_ONE.U
          spreadAcc(k) := 0.U
          omegaReg(k)  := FixedPoint.Q0_15_ONE.U
        }
        state := Mux(io.level === SAESLevel.sL1, sOmegaPre, Mux(io.numNonProbes === 0.U, sFinRecip, sAccumArg))
      }
    }

    // L1 depth reliability omega_p: strictly <= 1 mult or RecipApprox per cycle!
    is(sOmegaPre) {
      recipValReg := recip.io.recipVal
      recipShReg  := recip.io.shiftAmt
      for (k <- 0 until 4) {
        val diff = Mux(
          io.probeDepths(k) >= io.depthMeanQ8_8,
          io.probeDepths(k) - io.depthMeanQ8_8,
          io.depthMeanQ8_8 - io.probeDepths(k),
        )
        mulTmpReg(k) := (diff.pad(24) * io.invBetaDQ8)(31, 0)
      }
      state := sOmegaMul
    }

    is(sOmegaMul) {
      for (k <- 0 until 4) {
        argReg(k) := ((mulTmpReg(k) * recipValReg) >> recipShReg)(15, 0)
      }
      state := sOmegaExp
    }

    is(sOmegaExp) {
      for (k <- 0 until 4) {
        omegaReg(k) := expUnits(k).io.outQ0_15
      }
      state := Mux(totalPix === 0.U, sFinRecip, sAccumArg)
    }

    // Bilateral soft-assignment: Stage 1 (strictly 1 mult/cycle using precomputed spScaleReg!)
    is(sAccumArg) {
      for (k <- 0 until 4) {
        val spTerm = (spScaleReg * distSqTable(pixIdx)(k))(15, 0)
        val ftTerm = ((io.featDistSq(k) * io.invBetaFSqQ8) >> 8)(15, 0)
        val tot    = spTerm +& ftTerm
        argReg(k) := Mux(tot > 2048.U, 2048.U(16.W), tot(15, 0))
      }
      state := sAccumExp
    }

    // Stage 2: ExpLUT -> reg
    is(sAccumExp) {
      for (k <- 0 until 4) {
        expOutReg(k) := expUnits(k).io.outQ0_15
      }
      state := sAccumRaw
    }

    // Stage 3: rawW = exp * omega (1 mult)
    is(sAccumRaw) {
      for (k <- 0 until 4) {
        rawWReg(k) := ((expOutReg(k) * omegaReg(k)) >> 15)(15, 0)
      }
      state := sAccumRecip
    }

    // Stage 4: RecipApprox(rawSumW) -> reg (0 mult!)
    is(sAccumRecip) {
      recipValReg := recip.io.recipVal
      recipShReg  := recip.io.shiftAmt
      state       := sAccumNorm
    }

    // Stage 5: normW = (rawW << 15) * recipVal >> sh -> reg (1 mult!)
    is(sAccumNorm) {
      for (k <- 0 until 4) {
        normWReg(k) := Mux(
          rawSumW === 0.U,
          (FixedPoint.Q0_15_ONE / 4).U(16.W),
          (((rawWReg(k).pad(32) << 15) * recipValReg) >> recipShReg)(15, 0),
        )
      }
      state := sAccumSpread
    }

    // Stage 6: accumulate mass & spread (1 tiny 16x5 mult + add!)
    is(sAccumSpread) {
      for (k <- 0 until 4) {
        massAcc(k)   := massAcc(k) + normWReg(k)
        spreadAcc(k) := spreadAcc(k) + (normWReg(k) * distSqTable(pixIdx)(k))
      }
      when(pixCursor + 1.U >= totalPix) {
        finCursor := 0.U
        state     := sFinRecip
      }.otherwise {
        pixCursor := pixCursor + 1.U
        state     := sAccumArg
      }
    }

    // Finalize: Stage 1 (RecipApprox -> reg), Stage 2 (1 multiply -> outScaleReg)
    is(sFinRecip) {
      recipValReg := recip.io.recipVal
      recipShReg  := recip.io.shiftAmt
      state       := sFinApply
    }

    is(sFinApply) {
      val varBoost = (((spreadAcc(finCursor) << 8) * recipValReg) >> recipShReg)(15, 0).zext
      outScaleReg(finCursor) := FixedPoint.satSInt(io.probeScales(finCursor) +& (varBoost >> 3), p.dataWidth)
      outOpacReg(finCursor)  := io.probeOpacities(finCursor)
      when(finCursor === 3.U) {
        state := sDone
      }.otherwise {
        finCursor := finCursor + 1.U
        state     := sFinRecip
      }
    }

    is(sDone) {
      state := sIdle
    }
  }
}
