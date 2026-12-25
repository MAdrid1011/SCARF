package scarf.memory

import chisel3._
import chisel3.util._
import scarf.ScarfParams

class DRAMReadCmd(p: ScarfParams) extends Bundle {
  val addr     = UInt(p.addrWidth.W)
  val burstLen = UInt(8.W) // AXI4 ARLEN: actual beats = burstLen + 1 (1..256)
}

class DRAMReadData(p: ScarfParams) extends Bundle {
  val data = UInt(p.axiDataWidth.W)
  val last = Bool()
}

class DRAMWriteCmd(p: ScarfParams) extends Bundle {
  val addr     = UInt(p.addrWidth.W)
  val burstLen = UInt(8.W) // AXI4 AWLEN: actual beats = burstLen + 1
}

class DRAMWriteBeat(p: ScarfParams) extends Bundle {
  val data = UInt(p.axiDataWidth.W)
  val last = Bool()
}

/**
  * AXI4MasterPorts — Standard AXI4 read + write channel bundle (256-bit data).
  */
class AXI4MasterPorts(p: ScarfParams) extends Bundle {
  // Read Address Channel
  val arAddr  = Output(UInt(p.addrWidth.W))
  val arLen   = Output(UInt(8.W))
  val arValid = Output(Bool())
  val arReady = Input(Bool())

  // Read Data Channel
  val rData   = Input(UInt(p.axiDataWidth.W))
  val rValid  = Input(Bool())
  val rReady  = Output(Bool())
  val rLast   = Input(Bool())

  // Write Address Channel
  val awAddr  = Output(UInt(p.addrWidth.W))
  val awLen   = Output(UInt(8.W))
  val awValid = Output(Bool())
  val awReady = Input(Bool())

  // Write Data Channel
  val wData   = Output(UInt(p.axiDataWidth.W))
  val wValid  = Output(Bool())
  val wReady  = Input(Bool())
  val wLast   = Output(Bool())

  // Write Response Channel
  val bValid  = Input(Bool())
  val bReady  = Output(Bool())
}

/**
  * DRAMInterface — Full-Duplex AXI4 Burst Master with Independent Read & Write
  * Channels (supports concurrent S2 reads and S4 GGU writebacks!).
  */
class DRAMInterface(p: ScarfParams) extends Module {
  val io = IO(new Bundle {
    val rdCmd   = Flipped(Decoupled(new DRAMReadCmd(p)))
    val rdData  = Decoupled(new DRAMReadData(p))

    val wrCmd   = Flipped(Decoupled(new DRAMWriteCmd(p)))
    val wrBeat  = Flipped(Decoupled(new DRAMWriteBeat(p)))
    val wrBusy  = Output(Bool())

    // Hardware telemetry pulses
    val rdBeatFire  = Output(Bool())
    val wrBeatFire  = Output(Bool())
    val stallCycle  = Output(Bool())

    val axi     = new AXI4MasterPorts(p)
  })

  // ── Independent AXI4 Read Channel FSM + Zero-Mux Shift-Down Skid Buffer ──
  // slot0 drives io.rdData directly from pure FF Q-pins (ZERO output 2:1 mux!),
  // and sRdDrain drains slot0/slot1 cleanly so io.rdCmd.ready is a pure FF Q-pin.
  val sRdIdle :: sRdAddr :: sRdData :: sRdDrain :: Nil = Enum(4)
  val rdState   = RegInit(sRdIdle)
  val rdIdleReg = RegInit(true.B)
  val rdAddr    = RegInit(0.U(p.addrWidth.W))
  val rdLen     = RegInit(0.U(8.W))

  val slot0Valid = RegInit(false.B)
  val slot0Data  = RegInit(0.U(p.axiDataWidth.W))
  val slot0Last  = RegInit(false.B)
  val slot1Valid = RegInit(false.B)
  val slot1Data  = RegInit(0.U(p.axiDataWidth.W))
  val slot1Last  = RegInit(false.B)

  val skidCanEnq = !slot1Valid
  val skidEnq    = rdState === sRdData && io.axi.rValid && skidCanEnq
  val skidDeq    = slot0Valid && io.rdData.ready

  // Decouple 257-bit slot1Data/slot1Last write enable from io.rdData.ready (skidDeq)
  // so tileEngine/state -> io.rdData.ready NEVER drives a 257-FF fanout cone!
  when(skidEnq) {
    slot1Data := io.axi.rData
    slot1Last := io.axi.rLast
  }
  when(skidDeq) {
    when(slot1Valid) {
      slot0Valid := true.B
      slot0Data  := slot1Data
      slot0Last  := slot1Last
      slot1Valid := skidEnq
    }.elsewhen(skidEnq) {
      slot0Valid := true.B
      slot0Data  := io.axi.rData
      slot0Last  := io.axi.rLast
    }.otherwise {
      slot0Valid := false.B
    }
  }.elsewhen(skidEnq) {
    when(!slot0Valid) {
      slot0Valid := true.B
      slot0Data  := io.axi.rData
      slot0Last  := io.axi.rLast
    }.otherwise {
      slot1Valid := true.B
    }
  }

  io.rdCmd.ready     := rdIdleReg
  io.axi.arValid     := rdState === sRdAddr
  io.axi.arAddr      := rdAddr
  io.axi.arLen       := rdLen

  io.rdData.valid     := slot0Valid
  io.rdData.bits.data := slot0Data
  io.rdData.bits.last := slot0Last
  io.axi.rReady       := rdState === sRdData && skidCanEnq

  switch(rdState) {
    is(sRdIdle) {
      when(io.rdCmd.valid) {
        rdAddr    := io.rdCmd.bits.addr
        rdLen     := io.rdCmd.bits.burstLen
        rdIdleReg := false.B
        rdState   := sRdAddr
      }
    }
    is(sRdAddr) {
      when(io.axi.arReady) {
        rdState := sRdData
      }
    }
    is(sRdData) {
      when(skidEnq && io.axi.rLast) {
        rdState := sRdDrain
      }
    }
    is(sRdDrain) {
      when(!slot0Valid || (skidDeq && !slot1Valid)) {
        rdIdleReg := true.B
        rdState   := sRdIdle
      }
    }
  }

  // ── Independent AXI4 Write Channel FSM ──
  val sWrIdle :: sWrAddr :: sWrData :: sWrResp :: Nil = Enum(4)
  val wrState = RegInit(sWrIdle)
  val wrAddr  = RegInit(0.U(p.addrWidth.W))
  val wrLen   = RegInit(0.U(8.W))

  io.wrCmd.ready  := wrState === sWrIdle
  io.axi.awValid  := wrState === sWrAddr
  io.axi.awAddr   := wrAddr
  io.axi.awLen    := wrLen

  io.axi.wValid   := wrState === sWrData && io.wrBeat.valid
  io.axi.wData    := io.wrBeat.bits.data
  io.axi.wLast    := io.wrBeat.bits.last
  io.wrBeat.ready := wrState === sWrData && io.axi.wReady

  io.axi.bReady   := wrState === sWrResp
  io.wrBusy       := wrState =/= sWrIdle

  switch(wrState) {
    is(sWrIdle) {
      when(io.wrCmd.fire) {
        wrAddr  := io.wrCmd.bits.addr
        wrLen   := io.wrCmd.bits.burstLen
        wrState := sWrAddr
      }
    }
    is(sWrAddr) {
      when(io.axi.awReady) {
        wrState := sWrData
      }
    }
    is(sWrData) {
      when(io.wrBeat.fire && io.wrBeat.bits.last) {
        wrState := sWrResp
      }
    }
    is(sWrResp) {
      when(io.axi.bValid) {
        wrState := sWrIdle
      }
    }
  }

  io.rdBeatFire := io.rdData.fire
  io.wrBeatFire := io.wrBeat.fire
  io.stallCycle := (rdState === sRdData && !io.axi.rValid) ||
                   (rdState === sRdAddr && !io.axi.arReady) ||
                   (wrState === sWrData && io.wrBeat.valid && !io.axi.wReady)
}
