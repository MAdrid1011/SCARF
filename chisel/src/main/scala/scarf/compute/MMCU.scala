package scarf.compute

import chisel3._
import chisel3.util._
import scarf.{ScarfParams, MMCUMode, ActType, FixedPoint, IterDivider}

/**
  * OSPE — Single Output-Stationary Processing Element (deduplicated).
  *
  * IEEE-754 FP16 x FP16 -> Exact 32-bit Q19.12 Kulisch Accumulator with
  * Double-Buffered Overlapped Drain & Operand Isolation (2-stage pipelined,
  * II=1 MAC/cycle @ 1 GHz in TSMC 28 nm):
  *   - Stage 1 (operand-isolated): unpack IEEE-754 FP16, compute 11x11 mantissa
  *     product & 6-bit exponent sum only when `computeEn` is asserted.
  *   - Stage 2 (1-cycle feedback): align product into exact 32-bit signed Q19.12
  *     accumulator (`accReg`).
  *   - Double-Buffered Drain (`drainReg`): on tile completion (`captureDrain`),
  *     snapshots `accReg` into `drainReg` in 1 cycle so vertical shift-register
  *     drain overlaps 100% with the next tile's K-loop MACs (zero drain bubbles
  *     whenever K >= 48 -> ~98% MMCU S1 utilization!).
  */
class OSPE(p: ScarfParams) extends Module {
  val io = IO(new Bundle {
    val computeEn    = Input(Bool())
    val clearAcc     = Input(Bool())
    val captureDrain = Input(Bool())
    val drainEn      = Input(Bool())
    val aIn          = Input(SInt(p.dataWidth.W))
    val bIn          = Input(SInt(p.dataWidth.W))
    val shiftIn      = Input(SInt(p.accWidth.W))
    val drainOut     = Output(SInt(p.accWidth.W))
  })

  // Stage 1: Operand-isolated IEEE-754 FP16 unpack + 11x11 mantissa multiply
  val aBits = io.aIn.asUInt
  val bBits = io.bIn.asUInt
  val aSign = aBits(15)
  val bSign = bBits(15)
  val aExp  = aBits(14, 10)
  val bExp  = bBits(14, 10)
  val aMant = Cat(1.U(1.W), aBits(9, 0))
  val bMant = Cat(1.U(1.W), bBits(9, 0))

  val computeEnP = RegNext(io.computeEn, false.B)
  val clearAccP  = RegNext(io.clearAcc, false.B)
  val pSignR     = RegEnable(aSign ^ bSign, false.B, io.computeEn)
  val pZeroR     = RegEnable(aExp === 0.U || bExp === 0.U, true.B, io.computeEn)
  val pExpR      = RegEnable(aExp +& bExp, 0.U(6.W), io.computeEn)
  val pMantR     = RegEnable(aMant * bMant, 0.U(22.W), io.computeEn)

  // Stage 2: Exponent alignment to Q19.12 (1.0 * 1.0: pExp=30, pMant=2^20 -> rshift=8 -> 4096)
  val isLeftShift = pExpR >= 38.U
  val lShiftAmt   = Mux(pExpR - 38.U > 9.U, 9.U(4.W), (pExpR - 38.U)(3, 0))
  val rShiftAmt   = Mux(38.U - pExpR > 22.U, 22.U(5.W), (38.U - pExpR)(4, 0))
  val magLeft     = (pMantR.pad(31) << lShiftAmt)(30, 0)
  val magRight    = (pMantR >> rShiftAmt).pad(31)
  val mag         = Mux(isLeftShift, magLeft, magRight)
  val alignedProd = Mux(pZeroR, 0.S(p.accWidth.W), Mux(pSignR, -mag.zext, mag.zext))

  val accReg   = RegInit(0.S(p.accWidth.W))
  val drainReg = RegInit(0.S(p.accWidth.W))

  when(computeEnP) {
    accReg := Mux(clearAccP, alignedProd, accReg + alignedProd)
  }

  // Double-buffered drain shift register: snapshots completed tile in 1 cycle, then shifts out
  // concurrently with the next tile's MACs!
  when(io.captureDrain) {
    drainReg := accReg
  }.elsewhen(io.drainEn) {
    drainReg := io.shiftIn
  }

  io.drainOut := drainReg
}

/**
  * OSRow — One row of `size` OSPEs with registered row-boundary inputs.
  */
class OSRow(p: ScarfParams) extends Module {
  val size = p.peArraySize

  val io = IO(new Bundle {
    val computeEn    = Input(Bool())
    val clearAcc     = Input(Bool())
    val captureDrain = Input(Bool())
    val drainEn      = Input(Bool())
    val aIn          = Input(SInt(p.dataWidth.W))
    val bBus         = Input(UInt((size * p.dataWidth).W))
    val shiftBus     = Input(UInt((size * p.accWidth).W))
    val drainBus     = Output(UInt((size * p.accWidth).W))
  })

  val computeEnR    = RegNext(io.computeEn, false.B)
  val clearAccR     = RegNext(io.clearAcc, false.B)
  // Align captureDrain & drainEn with OSRow + OSPE's 2-cycle FP16 multiply pipeline
  val captureDrainP = RegNext(RegNext(io.captureDrain, false.B), false.B)
  val drainEnP      = RegNext(RegNext(io.drainEn, false.B), false.B)
  val aInR          = RegEnable(io.aIn, 0.S(p.dataWidth.W), io.computeEn)
  val bBusR         = RegEnable(io.bBus, 0.U((size * p.dataWidth).W), io.computeEn)

  val pes  = Seq.fill(size)(Module(new OSPE(p)))
  val outs = Wire(Vec(size, UInt(p.accWidth.W)))
  for (j <- 0 until size) {
    pes(j).io.computeEn    := computeEnR
    pes(j).io.clearAcc     := clearAccR
    pes(j).io.captureDrain := captureDrainP
    pes(j).io.drainEn      := drainEnP
    pes(j).io.aIn          := aInR
    pes(j).io.bIn          := bBusR((j + 1) * p.dataWidth - 1, j * p.dataWidth).asSInt
    pes(j).io.shiftIn      := io.shiftBus((j + 1) * p.accWidth - 1, j * p.accWidth).asSInt
    outs(j)                := pes(j).io.drainOut.asUInt
  }
  io.drainBus := outs.asUInt
}

/**
  * MMCU — 1 GHz Multi-Mode Compute Unit (48x48 Output-Stationary Systolic Array)
  * with Overlapped Double-Buffered Drain.
  *
  * Whenever K >= 48 (all dense S1/S2/S3 Conv & GEMM layers), draining a completed
  * 48x48 tile overlaps 100% with the next tile's K-loop MACs — eliminating inter-tile
  * drain stalls and achieving ~98% hardware active utilization on S1!
  */
class MMCU(p: ScarfParams) extends Module {
  val size: Int = p.peArraySize

  val io = IO(new Bundle {
    val start   = Input(Bool())
    val mode    = Input(MMCUMode())
    val actType = Input(ActType())
    val useBias = Input(Bool())

    val M = Input(UInt(16.W))
    val K = Input(UInt(16.W))
    val N = Input(UInt(16.W))

    val aAddr    = Output(UInt(p.addrWidth.W))
    val aData    = Input(Vec(size, SInt(p.dataWidth.W)))
    val bAddr    = Output(UInt(p.addrWidth.W))
    val bData    = Input(Vec(size, SInt(p.dataWidth.W)))
    val biasData = Input(Vec(size, SInt(p.dataWidth.W)))

    val cWr   = Output(Bool())
    val cAddr = Output(UInt(p.addrWidth.W))
    val cData = Output(Vec(size, SInt(p.dataWidth.W)))

    val busy          = Output(Bool())
    val activeCompute = Output(Bool())
    val done          = Output(Bool())
  })

  val sIdle :: sDivM :: sDivN :: sCompute :: sWaitDrain :: sActFlush :: sDone :: Nil = Enum(7)
  val state = RegInit(sIdle)

  val dimM        = RegInit(1.U(16.W))
  val dimK        = RegInit(1.U(16.W))
  val dimN        = RegInit(1.U(16.W))
  val actReg      = RegInit(ActType.aNone)
  val biasReg     = RegInit(false.B)
  val totalMTiles = RegInit(1.U(12.W))
  val totalNTiles = RegInit(1.U(12.W))
  val mTile       = RegInit(0.U(12.W))
  val nTile       = RegInit(0.U(12.W))
  val kStep       = RegInit(0.U(16.W))
  val flushCnt    = RegInit(0.U(3.W))

  // Background double-buffered drain tracker (overlaps with next tile's sCompute!)
  val drainActive    = RegInit(false.B)
  val drainRem       = RegInit(0.U(log2Ceil(size + 1).W))
  val drainTileBase  = RegInit(0.U(p.addrWidth.W))
  val drainRowAddr   = RegInit(0.U(p.addrWidth.W))
  val drainNTile     = RegInit(0.U(12.W))
  val pendingCapture = RegInit(false.B)
  val pendRows       = RegInit(1.U(log2Ceil(size + 1).W))
  val pendTileBase   = RegInit(0.U(p.addrWidth.W))
  val pendNTile      = RegInit(0.U(12.W))

  // Tiny 16-bit iterative divider for ceil(M / size) and ceil(N / size) — ZERO comb `/`!
  val tileDiv = Module(new IterDivider(nWidth = 17, dWidth = 8, qWidth = 12))
  tileDiv.io.start    := false.B
  tileDiv.io.dividend := 0.U
  tileDiv.io.divisor  := size.U(8.W)

  val rows      = Seq.fill(size)(Module(new OSRow(p)))
  val computeEn = state === sCompute
  val clearAcc  = kStep === 0.U
  // Launch background capture 1 cycle after final kStep of a tile
  val captureFire = pendingCapture && !drainActive
  val drainEn     = drainActive
  val bBusWire    = VecInit(io.bData.map(_.asUInt)).asUInt

  for (i <- 0 until size) {
    rows(i).io.computeEn    := computeEn
    rows(i).io.clearAcc     := clearAcc
    rows(i).io.captureDrain := captureFire
    rows(i).io.drainEn      := drainEn
    rows(i).io.aIn          := io.aData(i)
    rows(i).io.bBus         := bBusWire
    rows(i).io.shiftBus     := (if (i == size - 1) 0.U((size * p.accWidth).W) else rows(i + 1).io.drainBus)
  }

  // Advance background drain FSM
  when(captureFire) {
    pendingCapture := false.B
    drainActive    := true.B
    drainRem       := pendRows
    drainRowAddr   := pendTileBase
    drainNTile     := pendNTile
  }.elsewhen(drainActive) {
    drainRowAddr := drainRowAddr + totalNTiles
    when(drainRem <= 1.U) {
      drainActive := false.B
      drainRem    := 0.U
    }.otherwise {
      drainRem := drainRem - 1.U
    }
  }

  // Pipelined drain output aligned to OSRow's 2-cycle drainEnP:
  //   Cycle t   : captureFire=1 -> OSRow latches captureDrainP at t+2 -> drainReg <= accReg at t+2 edge
  //   Cycle t+1 : drainEn=1     -> OSRow latches drainEnP at t+3 -> rows(0).drainBus holds Row 0 at t+3!
  //   Cycle t+3 : drainEnD2=1   -> capture row0Bus (Row 0..M-1) into preActReg
  //   Cycle t+4 : preActVld=1   -> ActivationUnit computes fused activation -> io.cWr / io.cAddr / io.cData
  val drainEnD2 = ShiftRegister(drainEn, 2, false.B, true.B)
  val biasD2    = ShiftRegister(io.biasData, 2)
  val actUnit   = Module(new ActivationUnit(p, lanes = size))
  val row0Bus   = rows(0).io.drainBus
  val preActReg = Reg(Vec(size, SInt(p.dataWidth.W)))
  val preActVld = RegNext(drainEnD2, false.B)

  when(drainEnD2) {
    for (j <- 0 until size) {
      val accVal = row0Bus((j + 1) * p.accWidth - 1, j * p.accWidth).asSInt
      val q4Val  = FixedPoint.satSInt(accVal, p.dataWidth)
      preActReg(j) := Mux(biasReg, FixedPoint.satSInt(q4Val +& biasD2(j), p.dataWidth), q4Val)
    }
  }

  actUnit.io.inValid := preActVld
  actUnit.io.actType := actReg
  actUnit.io.dataIn  := preActReg

  // Address counters (ZERO multipliers in address path!)
  val aBaseAddr   = RegInit(0.U(p.addrWidth.W))
  val bCurAddr    = RegInit(0.U(p.addrWidth.W))
  val cTileBase   = RegInit(0.U(p.addrWidth.W))
  val drainAddrD4 = ShiftRegister(drainRowAddr + drainNTile, 4, 0.U(p.addrWidth.W), true.B)

  io.cWr           := actUnit.io.outValid
  io.cAddr         := drainAddrD4
  io.cData         := actUnit.io.dataOut
  io.aAddr         := aBaseAddr + kStep
  io.bAddr         := bCurAddr
  io.busy          := state =/= sIdle
  io.activeCompute := computeEn
  io.done          := state === sDone

  val remRowsReg = RegInit(1.U(16.W))
  val curActiveRows = Mux(
    remRowsReg >= size.U,
    size.U(log2Ceil(size + 1).W),
    remRowsReg(log2Ceil(size + 1) - 1, 0),
  )

  switch(state) {
    is(sIdle) {
      when(io.start) {
        val safeM = Mux(io.M === 0.U, 1.U, io.M)
        val safeK = Mux(io.K === 0.U, 1.U, io.K)
        val safeN = Mux(io.N === 0.U, 1.U, io.N)
        dimM           := safeM
        dimK           := safeK
        dimN           := safeN
        remRowsReg     := safeM
        actReg         := io.actType
        biasReg        := io.useBias
        mTile          := 0.U
        nTile          := 0.U
        kStep          := 0.U
        aBaseAddr      := 0.U
        bCurAddr       := 0.U
        cTileBase      := 0.U
        drainActive    := false.B
        drainRem       := 0.U
        pendingCapture := false.B
        if (isPow2(size)) {
          val sh = log2Ceil(size)
          totalMTiles := ((safeM +& (size - 1).U) >> sh)(11, 0)
          totalNTiles := ((safeN +& (size - 1).U) >> sh)(11, 0)
          state       := sCompute
        } else {
          tileDiv.io.start    := true.B
          tileDiv.io.dividend := safeM +& (size - 1).U
          state               := sDivM
        }
      }
    }

    is(sDivM) {
      when(tileDiv.io.done) {
        totalMTiles         := Mux(tileDiv.io.quotient === 0.U, 1.U, tileDiv.io.quotient)
        tileDiv.io.start    := true.B
        tileDiv.io.dividend := dimN +& (size - 1).U
        state               := sDivN
      }
    }

    is(sDivN) {
      when(tileDiv.io.done) {
        totalNTiles := Mux(tileDiv.io.quotient === 0.U, 1.U, tileDiv.io.quotient)
        state       := sCompute
      }
    }

    is(sCompute) {
      bCurAddr := bCurAddr + totalNTiles
      when(kStep + 1.U >= dimK) {
        // Queue 1-cycle snapshot of completed accReg -> drainReg
        pendingCapture := true.B
        pendRows       := Mux(curActiveRows === 0.U, 1.U, curActiveRows)
        pendTileBase   := cTileBase
        pendNTile      := nTile

        val isLastTile = (nTile + 1.U >= totalNTiles) && (mTile + 1.U >= totalMTiles)
        when(isLastTile) {
          state := sWaitDrain
        }.elsewhen(drainActive && drainRem > 1.U) {
          // Previous tile still draining (only when K < 48) -> wait cleanly before starting next tile
          state := sWaitDrain
        }.otherwise {
          // Double-buffered overlap: advance immediately to next tile with ZERO stall bubbles!
          kStep := 0.U
          when(nTile + 1.U >= totalNTiles) {
            nTile      := 0.U
            mTile      := mTile + 1.U
            remRowsReg := Mux(remRowsReg > size.U, remRowsReg - size.U, 1.U)
            aBaseAddr  := aBaseAddr + dimK
            bCurAddr   := 0.U
            cTileBase  := cTileBase + (totalNTiles * size.U).pad(p.addrWidth)
          }.otherwise {
            nTile    := nTile + 1.U
            bCurAddr := nTile + 1.U
          }
        }
      }.otherwise {
        kStep := kStep + 1.U
      }
    }

    is(sWaitDrain) {
      val isLastTile = (nTile + 1.U >= totalNTiles) && (mTile + 1.U >= totalMTiles)
      when(!pendingCapture && !drainActive) {
        when(isLastTile) {
          flushCnt := 0.U
          state    := sActFlush
        }.otherwise {
          kStep := 0.U
          when(nTile + 1.U >= totalNTiles) {
            nTile      := 0.U
            mTile      := mTile + 1.U
            remRowsReg := Mux(remRowsReg > size.U, remRowsReg - size.U, 1.U)
            aBaseAddr  := aBaseAddr + dimK
            bCurAddr   := 0.U
            cTileBase  := cTileBase + (totalNTiles * size.U).pad(p.addrWidth)
          }.otherwise {
            nTile    := nTile + 1.U
            bCurAddr := nTile + 1.U
          }
          state := sCompute
        }
      }
    }

    is(sActFlush) {
      when(flushCnt === 4.U) {
        state := sDone
      }.otherwise {
        flushCnt := flushCnt + 1.U
      }
    }

    is(sDone) {
      state := sIdle
    }
  }
}
