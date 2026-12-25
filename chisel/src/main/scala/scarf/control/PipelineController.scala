package scarf.control

import chisel3._
import chisel3.util._
import scarf._
import scarf.memory.{DRAMReadCmd, DRAMReadData, DRAMWriteCmd, DRAMWriteBeat}

/**
  * PipelineController — Programmable 128-bit ISA Fetch / Decode / Dispatch FSM.
  *
  * Executes compiled model instruction streams (TranSplat, MVSplat, DepthSplat)
  * sequentially from DRAM (2 instructions per 256-bit AXI beat):
  *   - DMA_LOAD / DMA_STORE : burst transfers between DRAM & on-chip SPMs
  *   - CONV / GEMM          : dispatches tiled matrix ops to shared 48x48 MMCU
  *   - VEC_OP               : dispatches SIMD / Norm / Softmax ops to VectorALU
  *   - BILINEAR             : dispatches standalone upsampling (e.g., DepthSplat DPT)
  *   - TILE_FUSED           : dispatches Fused S2-S3-S4 probe-first TileEngine
  *   - FENCE                : waits for GGUArray queue & AXI writes to drain
  *   - HALT                 : completes execution and asserts done
  */
class PipelineController(p: ScarfParams) extends Module {
  val io = IO(new Bundle {
    val start       = Input(Bool())
    val config      = Input(new RuntimeConfig(p))

    val busy        = Output(Bool())
    val done        = Output(Bool())
    val activeStage = Output(UInt(2.W))
    val pcOut       = Output(UInt(16.W))

    // DRAM Read & Write channels (for instruction fetch + explicit DMA ops)
    val rdCmd       = Decoupled(new DRAMReadCmd(p))
    val rdData      = Flipped(Decoupled(new DRAMReadData(p)))
    val wrCmd       = Decoupled(new DRAMWriteCmd(p))
    val wrBeat      = Decoupled(new DRAMWriteBeat(p))
    val dramWrBusy  = Input(Bool())

    // On-chip SPM write/read strobes during DMA_LOAD / DMA_STORE
    val spmBufSel   = Output(UInt(2.W)) // 0=Weight, 1=Feature, 2=Tile
    val spmWrEn     = Output(Bool())
    val spmAddr     = Output(UInt(16.W))
    val spmWrData   = Output(UInt(p.axiDataWidth.W))
    val spmRdData   = Input(UInt(p.axiDataWidth.W))
    val featSwap    = Output(Bool())

    // MMCU dispatch
    val mmcuStart   = Output(Bool())
    val mmcuMode    = Output(MMCUMode())
    val mmcuAct     = Output(ActType())
    val mmcuUseBias = Output(Bool())
    val mmcuM       = Output(UInt(16.W))
    val mmcuK       = Output(UInt(16.W))
    val mmcuN       = Output(UInt(16.W))
    val mmcuDone    = Input(Bool())

    // Standalone BilinearUnit / VectorALU execution
    val vecActive   = Output(Bool())
    val vecOp       = Output(UInt(4.W))
    val bilActive   = Output(Bool())

    // TileEngine dispatch
    val tileStart         = Output(Bool())
    val tileNumTiles      = Output(UInt(16.W))
    val tileFeatDim       = Output(UInt(10.W))
    val tileNumDepthCands = Output(UInt(8.W))
    val tileFeatGridW     = Output(UInt(10.W))
    val tileTgtGridW      = Output(UInt(10.W))
    val tileDone          = Input(Bool())
    val tileStage         = Input(UInt(2.W))

    // GGU status for FENCE
    val gguBusy     = Input(Bool())
  })

  val sIdle :: sFetchPrep :: sFetchCmd :: sFetchData :: sDecode :: sExecDMA_RdCmd :: sExecDMA_RdData :: sExecDMA_WrCmd :: sExecDMA_WrData :: sExecMMCU :: sExecVec :: sExecBil :: sExecTile :: sFence :: sDone :: Nil = Enum(15)
  val state = RegInit(sIdle)

  val pc            = RegInit(0.U(16.W))
  val instCountReg  = RegInit(0.U(16.W))
  val curInst       = Reg(new ScarfInst)
  val fetchAddrReg  = RegInit(0.U(32.W))

  // 2-instruction fetch cache (1 x 256-bit AXI beat holds 2 x 128-bit instructions)
  val fetchedBeat   = Reg(UInt(256.W))
  val beatValid     = RegInit(false.B)
  val beatBasePC    = RegInit(0.U(16.W))

  // DMA / Vec / Bil counters
  val dmaRemBeats   = RegInit(0.U(16.W))
  val dmaDramAddr   = RegInit(0.U(32.W))
  val dmaSpmAddr    = RegInit(0.U(16.W))
  val dmaBurstRem   = RegInit(0.U(8.W))
  val vecRemCycles  = RegInit(0.U(24.W))

  io.busy := state =/= sIdle && state =/= sDone
  io.done := state === sDone
  io.pcOut := pc
  io.activeStage := Mux(
    state === sExecTile,
    io.tileStage,
    Mux(state === sFence, StageTag.S4, curInst.stageTag),
  )

  // Defaults
  io.rdCmd.valid         := false.B
  io.rdCmd.bits.addr     := 0.U
  io.rdCmd.bits.burstLen := 0.U
  io.rdData.ready        := false.B

  io.wrCmd.valid         := false.B
  io.wrCmd.bits.addr     := 0.U
  io.wrCmd.bits.burstLen := 0.U
  io.wrBeat.valid        := false.B
  io.wrBeat.bits.data    := io.spmRdData
  io.wrBeat.bits.last    := false.B

  io.spmBufSel := curInst.normType(1, 0)
  io.spmWrEn   := false.B
  io.spmAddr   := dmaSpmAddr
  io.spmWrData := io.rdData.bits.data
  io.featSwap  := false.B

  io.mmcuStart   := false.B
  io.mmcuMode    := Mux(curInst.opcode === ScarfOpcode.CONV, MMCUMode.mConv,
                        Mux(curInst.flags(1), MMCUMode.mAttn, MMCUMode.mGEMM))
  io.mmcuAct     := MuxLookup(curInst.actType, ActType.aNone)(Seq(
    1.U -> ActType.aReLU,
    2.U -> ActType.aGELU,
    3.U -> ActType.aSiLU,
    4.U -> ActType.aSigmoid,
  ))
  io.mmcuUseBias := curInst.flags(0)
  io.mmcuM       := curInst.dimM
  io.mmcuK       := curInst.dimK
  io.mmcuN       := curInst.dimN

  io.vecActive := state === sExecVec
  io.vecOp     := curInst.flags
  io.bilActive := state === sExecBil

  io.tileStart         := false.B
  io.tileNumTiles      := curInst.dimM
  io.tileFeatDim       := curInst.dimK(9, 0)
  io.tileNumDepthCands := curInst.dimN(7, 0)
  io.tileFeatGridW     := curInst.srcAddr(9, 0)
  io.tileTgtGridW      := curInst.dstAddr(9, 0)

  switch(state) {
    is(sIdle) {
      when(io.start) {
        pc           := 0.U
        instCountReg := io.config.instCount
        beatValid    := false.B
        state        := Mux(io.config.instCount === 0.U, sDone, sFetchPrep)
      }
    }

    // Precompute fetch check & byte address into FFs so sFetchCmd drives DRAMInterface
    // rdCmd directly from pure registers (ZERO pc -> dramIF/rdAddr combinational path!)
    is(sFetchPrep) {
      when(pc >= instCountReg) {
        state := sFence
      }.elsewhen(beatValid && (pc === beatBasePC + 1.U)) {
        // Second 128-bit instruction already resident in the fetched 256-bit beat!
        curInst := ScarfInst.decode(fetchedBeat(255, 128))
        state   := sDecode
      }.otherwise {
        fetchAddrReg := io.config.instBaseAddr + ((pc >> 1).pad(32) << 5)
        state        := sFetchCmd
      }
    }

    is(sFetchCmd) {
      io.rdCmd.valid         := true.B
      io.rdCmd.bits.addr     := fetchAddrReg
      io.rdCmd.bits.burstLen := 0.U // 1 beat = 2 instructions
      when(io.rdCmd.fire) {
        state := sFetchData
      }
    }

    is(sFetchData) {
      io.rdData.ready := true.B
      when(io.rdData.fire) {
        fetchedBeat := io.rdData.bits.data
        beatBasePC  := Cat(pc(15, 1), 0.U(1.W))
        beatValid   := true.B
        curInst     := ScarfInst.decode(
          Mux(pc(0), io.rdData.bits.data(255, 128), io.rdData.bits.data(127, 0)),
        )
        state       := sDecode
      }
    }

    is(sDecode) {
      switch(curInst.opcode) {
        is(ScarfOpcode.NOP) {
          pc    := pc + 1.U
          state := sFetchPrep
        }

        is(ScarfOpcode.DMA_LOAD) {
          dmaRemBeats := Mux(curInst.dimM === 0.U, 1.U, curInst.dimM)
          dmaDramAddr := curInst.srcAddr
          dmaSpmAddr  := curInst.dstAddr(15, 0)
          state       := sExecDMA_RdCmd
        }

        is(ScarfOpcode.DMA_STORE) {
          dmaRemBeats := Mux(curInst.dimM === 0.U, 1.U, curInst.dimM)
          dmaDramAddr := curInst.dstAddr
          dmaSpmAddr  := curInst.srcAddr(15, 0)
          state       := sExecDMA_WrCmd
        }

        is(ScarfOpcode.CONV, ScarfOpcode.GEMM) {
          io.mmcuStart := true.B
          state        := sExecMMCU
        }

        is(ScarfOpcode.VEC_OP) {
          // dimM * dimN elements processed at vectorWidth (power of 2) elems/cycle — ZERO comb `/`!
          val totalElems = curInst.dimM.pad(24) * Mux(curInst.dimN === 0.U, 1.U, curInst.dimN)
          val vecShift   = log2Ceil(p.vectorWidth)
          val cyc        = (totalElems +& (p.vectorWidth - 1).U) >> vecShift
          vecRemCycles  := Mux(cyc === 0.U, 1.U, cyc)
          state         := sExecVec
        }

        is(ScarfOpcode.BILINEAR) {
          // dimK pixels * ceil(dimN channels / 32) cycles (power of 2) — ZERO comb `/`!
          val bilShift  = log2Ceil(p.bilinearChannels)
          val chStripes = (Mux(curInst.dimN === 0.U, p.bilinearChannels.U, curInst.dimN) +& (p.bilinearChannels - 1).U) >> bilShift
          val cyc       = Mux(curInst.dimK === 0.U, 1.U, curInst.dimK).pad(24) * chStripes
          vecRemCycles := Mux(cyc === 0.U, 1.U, cyc)
          state        := sExecBil
        }

        is(ScarfOpcode.TILE_FUSED) {
          io.tileStart := true.B
          state        := sExecTile
        }

        is(ScarfOpcode.FENCE) {
          state := sFence
        }

        is(ScarfOpcode.HALT) {
          state := sFence
        }
      }
    }

    // ── DMA_LOAD (64-beat AXI4 bursts) ──
    is(sExecDMA_RdCmd) {
      val burst = Mux(dmaRemBeats > 64.U, 64.U, dmaRemBeats)
      io.rdCmd.valid         := true.B
      io.rdCmd.bits.addr     := dmaDramAddr
      io.rdCmd.bits.burstLen := (burst - 1.U)(7, 0)
      when(io.rdCmd.fire) {
        dmaBurstRem := burst(7, 0)
        state       := sExecDMA_RdData
      }
    }

    is(sExecDMA_RdData) {
      io.rdData.ready := true.B
      when(io.rdData.fire) {
        io.spmWrEn  := true.B
        dmaSpmAddr  := dmaSpmAddr + 1.U
        dmaDramAddr := dmaDramAddr + p.axiBeatBytes.U
        dmaRemBeats := dmaRemBeats - 1.U
        when(io.rdData.bits.last) {
          when(dmaRemBeats <= 1.U) {
            io.featSwap := curInst.flags(2)
            pc          := pc + 1.U
            state       := sFetchPrep
          }.otherwise {
            state := sExecDMA_RdCmd
          }
        }
      }
    }

    // ── DMA_STORE (64-beat AXI4 bursts) ──
    is(sExecDMA_WrCmd) {
      val burst = Mux(dmaRemBeats > 64.U, 64.U, dmaRemBeats)
      io.wrCmd.valid         := true.B
      io.wrCmd.bits.addr     := dmaDramAddr
      io.wrCmd.bits.burstLen := (burst - 1.U)(7, 0)
      when(io.wrCmd.fire) {
        dmaBurstRem := burst(7, 0)
        state       := sExecDMA_WrData
      }
    }

    is(sExecDMA_WrData) {
      io.wrBeat.valid     := true.B
      io.wrBeat.bits.data := io.spmRdData
      io.wrBeat.bits.last := dmaBurstRem === 1.U
      when(io.wrBeat.fire) {
        dmaSpmAddr  := dmaSpmAddr + 1.U
        dmaDramAddr := dmaDramAddr + p.axiBeatBytes.U
        dmaRemBeats := dmaRemBeats - 1.U
        dmaBurstRem := dmaBurstRem - 1.U
        when(dmaBurstRem === 1.U) {
          when(dmaRemBeats <= 1.U) {
            pc    := pc + 1.U
            state := sFetchPrep
          }.otherwise {
            state := sExecDMA_WrCmd
          }
        }
      }
    }

    is(sExecMMCU) {
      when(io.mmcuDone) {
        pc    := pc + 1.U
        state := sFetchPrep
      }
    }

    is(sExecVec) {
      when(vecRemCycles <= 1.U) {
        pc    := pc + 1.U
        state := sFetchPrep
      }.otherwise {
        vecRemCycles := vecRemCycles - 1.U
      }
    }

    is(sExecBil) {
      when(vecRemCycles <= 1.U) {
        pc    := pc + 1.U
        state := sFetchPrep
      }.otherwise {
        vecRemCycles := vecRemCycles - 1.U
      }
    }

    is(sExecTile) {
      when(io.tileDone) {
        pc    := pc + 1.U
        state := sFetchPrep
      }
    }

    is(sFence) {
      when(!io.gguBusy && !io.dramWrBusy) {
        when(curInst.opcode === ScarfOpcode.HALT || pc >= instCountReg) {
          state := sDone
        }.otherwise {
          pc    := pc + 1.U
          state := sFetchPrep
        }
      }
    }

    is(sDone) {
      when(io.start) {
        pc           := 0.U
        instCountReg := io.config.instCount
        beatValid    := false.B
        state        := Mux(io.config.instCount === 0.U, sDone, sFetchPrep)
      }
    }
  }
}
