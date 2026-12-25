package scarf.fsdr

import chisel3._
import chisel3.util._
import scarf.{ScarfParams, RecipApprox}

/**
  * Local depth-consistency guard for FSDR (ZERO combinational divider).
  */
class FSDRLocalDepthValidity(p: ScarfParams) extends Module {
  val io = IO(new Bundle {
    val cachedDepth     = Input(UInt(p.depthWidth.W))
    val localDepthMean  = Input(UInt(p.depthWidth.W))
    val localDepthCount = Input(UInt(8.W))
    val gammaQ10        = Input(UInt(10.W))
    val valid           = Output(Bool())
  })

  val diff = Mux(
    io.cachedDepth >= io.localDepthMean,
    io.cachedDepth - io.localDepthMean,
    io.localDepthMean - io.cachedDepth,
  )
  val scaledDiff = diff.pad(27) << 10
  val allowed    = io.localDepthMean.pad(27) * io.gammaQ10.pad(27)
  io.valid := io.localDepthCount < 2.U || io.localDepthMean === 0.U || (scaledDiff <= allowed)
}

/**
  * FSDRSubsystem — 1 GHz Integrated LSHHashUnit + FSDRCache + LocalDepthValidity.
  *
  * Eliminates combinational division (`localDepthSum / localDepthCount`) using
  * `RecipApprox` (64-entry LUT) -> 100% 1 GHz clean!
  */
class FSDRSubsystem(p: ScarfParams) extends Module {
  val io = IO(new Bundle {
    val frameFlush = Input(Bool())
    val tileReset  = Input(Bool())

    val fsdrEnabled   = Input(Bool())
    val hammingThresh = Input(UInt(5.W))
    val contractShift = Input(UInt(3.W))
    val gammaQ10      = Input(UInt(10.W))
    val numDepthCands = Input(UInt(8.W))

    val queryStart     = Input(Bool())
    val featureIn      = Input(Vec(p.lshFeatureDim, SInt(p.dataWidth.W)))
    val queryDone      = Output(Bool())
    val useNarrow      = Output(Bool())
    val localRejected  = Output(Bool())
    val anchorDepth    = Output(UInt(p.depthWidth.W))
    val execCandidates = Output(UInt(8.W))
    val querySig       = Output(UInt(p.lshDim.W))

    val updateValid    = Input(Bool())
    val updateSig      = Input(UInt(p.lshDim.W))
    val updateDepth    = Input(UInt(p.depthWidth.W))

    val cacheOccupancy = Output(UInt(log2Ceil(p.fsdrCacheEntries + 1).W))
  })

  val hasher   = Module(new LSHHashUnit(p))
  val cache    = Module(new FSDRCache(p))
  val validity = Module(new FSDRLocalDepthValidity(p))
  val recipCnt = Module(new RecipApprox(8))

  val localDepthSum   = RegInit(0.U(24.W))
  val localDepthCount = RegInit(0.U(8.W))
  val localMeanReg    = RegInit(0.U(p.depthWidth.W))

  when(io.frameFlush || io.tileReset) {
    localDepthSum   := 0.U
    localDepthCount := 0.U
  }.elsewhen(io.updateValid) {
    localDepthSum := localDepthSum + io.updateDepth
    when(localDepthCount =/= 255.U) {
      localDepthCount := localDepthCount + 1.U
    }
  }

  // Pipelined local mean update via RecipApprox (ZERO combinational `/`!)
  recipCnt.io.denom := localDepthCount
  localMeanReg := Mux(
    localDepthCount === 0.U,
    0.U(p.depthWidth.W),
    ((localDepthSum * recipCnt.io.recipVal) >> recipCnt.io.shiftAmt)(p.depthWidth - 1, 0),
  )

  val sIdle :: sHash :: sLookup :: sWaitLookup :: sDone :: Nil = Enum(5)
  val state = RegInit(sIdle)

  val sigReg       = RegInit(0.U(p.lshDim.W))
  val narrowReg    = RegInit(false.B)
  val rejectReg    = RegInit(false.B)
  val anchorReg    = RegInit(0.U(p.depthWidth.W))
  val execCandsReg = RegInit(0.U(8.W))

  hasher.io.start     := state === sIdle && io.queryStart && io.fsdrEnabled
  hasher.io.featureIn := io.featureIn

  cache.io.flush         := io.frameFlush
  cache.io.lookupEn      := state === sLookup
  cache.io.lookupSig     := sigReg
  cache.io.hammingThresh := io.hammingThresh
  cache.io.insertEn      := io.updateValid && io.fsdrEnabled
  cache.io.insertSig     := io.updateSig
  cache.io.insertDepth   := io.updateDepth

  validity.io.cachedDepth     := cache.io.hitDepth
  validity.io.localDepthMean  := localMeanReg
  validity.io.localDepthCount := localDepthCount
  validity.io.gammaQ10        := io.gammaQ10

  // Larger CAMs (64/128) incur +1/+2 extra tree-pipelining cycles (Section VI-C.a)
  val extraCamCycles = if (p.fsdrCacheEntries <= 32) 0 else log2Ceil(p.fsdrCacheEntries) - 5
  val camWaitCnt     = RegInit(0.U(3.W))

  val narrowedCount = {
    val shifted = io.numDepthCands >> io.contractShift
    Mux(shifted === 0.U, 1.U, shifted)
  }

  io.queryDone      := state === sDone
  io.useNarrow      := narrowReg
  io.localRejected  := rejectReg
  io.anchorDepth    := anchorReg
  io.execCandidates := execCandsReg
  io.querySig       := sigReg
  io.cacheOccupancy := cache.io.occupancy

  switch(state) {
    is(sIdle) {
      when(io.queryStart) {
        narrowReg    := false.B
        rejectReg    := false.B
        anchorReg    := 0.U
        execCandsReg := io.numDepthCands
        state        := Mux(io.fsdrEnabled, sHash, sDone)
      }
    }

    is(sHash) {
      when(hasher.io.done) {
        sigReg     := hasher.io.signature
        camWaitCnt := 0.U
        state      := sLookup
      }
    }

    is(sLookup) {
      state := sWaitLookup
    }

    is(sWaitLookup) {
      when(cache.io.lookupValid) {
        val accepted = cache.io.hit && validity.io.valid
        narrowReg    := accepted
        rejectReg    := cache.io.hit && !validity.io.valid
        anchorReg    := Mux(accepted, cache.io.hitDepth, 0.U)
        execCandsReg := Mux(accepted, narrowedCount, io.numDepthCands)
        when(extraCamCycles.U === 0.U) {
          state := sDone
        }.otherwise {
          camWaitCnt := 1.U
        }
      }.elsewhen(camWaitCnt > 0.U) {
        when(camWaitCnt >= extraCamCycles.U) {
          state := sDone
        }.otherwise {
          camWaitCnt := camWaitCnt + 1.U
        }
      }
    }

    is(sDone) {
      state := sIdle
    }
  }
}
