package scarf

import chisel3._
import chisel3.util._

/**
  * Parameterized architectural configuration for the SCARF accelerator.
  *
  * Default values match the 28 nm ASIC target (48x48 MMCU, 32-PE GGU array,
  * 32-ch BilinearUnit, 64-wide VectorALU, 32-entry FSDR CAM, 448 KB on-chip SRAM,
  * 256-bit AXI4 interface matching LPDDR4X-4266 peak bandwidth at 1 GHz).
  * Every sizing parameter is exposed so unit tests and hardware sensitivity
  * sweeps elaborate directly from the same RTL source without magic numbers.
  */
case class ScarfParams(
    peArraySize: Int = 48,
    dataWidth: Int = 16,           // Signed Q4.12 features/weights/SH
    dataFracBits: Int = 12,
    depthWidth: Int = 16,          // Unsigned Q8.8 metric depth
    depthFracBits: Int = 8,
    accWidth: Int = 32,            // Signed Q8.24 / Q16.16 accumulators & geometry
    geomFracBits: Int = 16,
    addrWidth: Int = 32,
    axiDataWidth: Int = 256,       // 32 B/cycle @ 1 GHz ≈ LPDDR4X-4266 (34.1 GB/s)
    coordFracBits: Int = 8,
    bilinearChannels: Int = 32,
    vectorWidth: Int = 64,
    vectorLanes: Int = 8,
    gguPECount: Int = 32,
    gguQueueDepth: Int = 4,
    fsdrCacheEntries: Int = 32,
    lshDim: Int = 16,
    lshFeatureDim: Int = 128,
    lshLanes: Int = 8,             // 16 ch x 8-lane VecFMA = 16 MAC cycles
    lutSize: Int = 256,
    weightBufferBytes: Int = 128 * 1024,
    featureBufferBytes: Int = 256 * 1024,
    tileBufferBytes: Int = 64 * 1024,
    maxTilePixels: Int = 16,       // Default 4x4 tile (supports up to 4x4 natively in TileBuf)
) {
  require(peArraySize > 0)
  require(axiDataWidth >= 64 && (axiDataWidth % 32 == 0))
  require(vectorWidth % vectorLanes == 0)
  require(lshFeatureDim % lshLanes == 0)
  require(isPow2(fsdrCacheEntries))
  require(isPow2(lutSize))

  val axiBeatBytes: Int = axiDataWidth / 8
  val elemsPerBeat: Int = axiDataWidth / dataWidth
  val lshProjectCycles: Int = lshFeatureDim / lshLanes
}

object ScarfParams {
  val default: ScarfParams = ScarfParams()
}

/** Pipeline stage identifiers used for hardware performance counters. */
object StageTag {
  val S1: UInt = 0.U(2.W)
  val S2: UInt = 1.U(2.W)
  val S3: UInt = 2.U(2.W)
  val S4: UInt = 3.U(2.W)
}

/** MMCU operating modes. */
object MMCUMode extends ChiselEnum {
  val mConv, mGEMM, mAttn = Value
}

/** Activation types supported by ActivationUnit. */
object ActType extends ChiselEnum {
  val aNone, aReLU, aGELU, aSiLU, aSigmoid = Value
}

/** Normalization types supported by NormUnit. */
object NormType extends ChiselEnum {
  val nNone, nBatch, nLayer, nInstance, nGroup = Value
}

/** SAES tile routing hierarchy (first-hit: L0 -> L1 -> Full). */
object SAESLevel extends ChiselEnum {
  val sFull, sL0, sL1 = Value
}

/**
  * SCARF Hardware ISA Opcodes (128-bit fixed-width instruction descriptors).
  *
  * Matches Section IV-D: a single programmable hardware substrate executes
  * TranSplat, MVSplat, and DepthSplat via compiled instruction streams.
  */
object ScarfOpcode {
  val NOP: UInt         = 0.U(4.W)
  val DMA_LOAD: UInt    = 1.U(4.W) // DRAM -> on-chip SPM (weight/feature/tile)
  val DMA_STORE: UInt   = 2.U(4.W) // on-chip SPM -> DRAM
  val CONV: UInt        = 3.U(4.W) // MMCU im2col GEMM + optional fused norm/act
  val GEMM: UInt        = 4.U(4.W) // MMCU GEMM / Attention + optional fused norm/act
  val VEC_OP: UInt      = 5.U(4.W) // VectorALU / Norm / Activation / Softmax
  val BILINEAR: UInt    = 6.U(4.W) // 32-ch BilinearUnit standalone interpolation
  val TILE_FUSED: UInt  = 7.U(4.W) // Fused S2-S3-S4 probe-first tile pipeline
  val FENCE: UInt       = 8.U(4.W) // Drain GGU queue and outstanding AXI writes
  val HALT: UInt        = 9.U(4.W) // Complete execution and assert done
}

/**
  * Decoded 128-bit SCARF instruction descriptor.
  *
  * Bit layout (little-endian 128-bit word):
  *   [3:0]     opcode
  *   [5:4]     stageTag (S1=0, S2=1, S3=2, S4=3)
  *   [8:6]     actType / subOp
  *   [11:9]    normType / dstBuf (0=Weight, 1=Feature, 2=Tile)
  *   [15:12]   flags (bit0=useBias, bit1=attnMode, bit2=tileAligned, bit3=reserved)
  *   [31:16]   dimM   (GEMM M, or DMA beats, or numTiles for TILE_FUSED)
  *   [47:32]   dimK   (GEMM K, or Bilinear pixels, or featureDim for TILE_FUSED)
  *   [63:48]   dimN   (GEMM N, or channels, or numDepthCands for TILE_FUSED)
  *   [95:64]   srcAddr (DRAM byte address or SPM offset)
  *   [127:96]  dstAddr (DRAM byte address, weight address, or auxiliary descriptor ptr)
  */
class ScarfInst extends Bundle {
  val dstAddr  = UInt(32.W)
  val srcAddr  = UInt(32.W)
  val dimN     = UInt(16.W)
  val dimK     = UInt(16.W)
  val dimM     = UInt(16.W)
  val flags    = UInt(4.W)
  val normType = UInt(3.W)
  val actType  = UInt(3.W)
  val stageTag = UInt(2.W)
  val opcode   = UInt(4.W)
}

object ScarfInst {
  def decode(word: UInt): ScarfInst = {
    require(word.getWidth == 128)
    val inst = Wire(new ScarfInst)
    inst.opcode   := word(3, 0)
    inst.stageTag := word(5, 4)
    inst.actType  := word(8, 6)
    inst.normType := word(11, 9)
    inst.flags    := word(15, 12)
    inst.dimM     := word(31, 16)
    inst.dimK     := word(47, 32)
    inst.dimN     := word(63, 48)
    inst.srcAddr  := word(95, 64)
    inst.dstAddr  := word(127, 96)
    inst
  }
}

/**
  * Runtime hardware configuration exposed through AXI4-Lite MMIO registers.
  * Controls architectural knobs cleanly across all models and ablation modes.
  */
class RuntimeConfig(p: ScarfParams) extends Bundle {
  // Program stream
  val instBaseAddr        = UInt(32.W)
  val instCount           = UInt(16.W)

  // FSDR configuration
  val fsdrEnabled         = Bool()
  val fsdrHammingThresh   = UInt(5.W)   // default 3
  val fsdrContractShift   = UInt(3.W)   // log2(R), default 2 (R=4 => D/4)
  val fsdrDepthGammaQ10   = UInt(10.W)  // Q0.10 local depth validity tolerance

  // SAES configuration
  val saesEnabled         = Bool()
  val saesTileSize        = UInt(5.W)   // T (default 4)
  val saesFeatVarThresh   = UInt(32.W)  // tau_f in Q8.24 squared feature variance
  val saesDepthVarThresh  = UInt(32.W)  // tau_d^2 in Q16.16 squared depth variance
  val saesL0Anchors       = UInt(5.W)   // retained Gaussians on L0 (default 4)
  val saesL1Anchors       = UInt(5.W)   // retained Gaussians on L1 (default 8)
  val saesInvBetaXSqQ8    = UInt(16.W)  // 1/beta_x^2 in Q8.8
  val saesInvBetaFSqQ8    = UInt(16.W)  // 1/beta_f^2 in Q8.8
  val saesInvBetaDQ8      = UInt(16.W)  // 1/beta_d   in Q8.8

  // TileEngine workload geometry & base pointers (set per model/frame)
  val tileFeatBaseAddr    = UInt(32.W)  // Tile-aligned S1 ref features in DRAM
  val tgtFeatBaseAddr     = UInt(32.W)  // Target-view features in DRAM
  val depthCandBaseAddr   = UInt(32.W)  // Global depth candidates D (Q8.8)
  val gaussianOutBaseAddr = UInt(32.W)  // Output compact Gaussians in DRAM
  val tileUnetK           = UInt(16.W)  // Per-tile U-Net refinement K dim on MMCU
  val tileS3HeadK         = UInt(16.W)  // Per-tile S3 Gaussian head K dim on MMCU
  val tileS3HeadN         = UInt(16.W)  // Per-tile S3 Gaussian head N dim on MMCU
  val shDegree            = UInt(3.W)   // SH degree (2 for DepthSplat, 4 for Tran/MV)
  val numViews            = UInt(4.W)   // Number of context views (typically 2)

  // Camera intrinsics & extrinsics in signed Q16.16 for GGU PositionCalc
  val camInvFx            = SInt(32.W)
  val camInvFy            = SInt(32.W)
  val camCx               = SInt(32.W)
  val camCy               = SInt(32.W)
  val camExtrinsics       = Vec(12, SInt(32.W)) // [R00..R22, tx, ty, tz] in Q16.16
}

/**
  * Hardware performance and mechanism counters readable via MMIO.
  * Every metric reported in evaluation comes directly from these RTL registers.
  */
class PerfCounters extends Bundle {
  val totalCycles         = UInt(64.W)
  val s1Cycles            = UInt(64.W)
  val s2Cycles            = UInt(64.W)
  val s3Cycles            = UInt(64.W)
  val s4TailCycles        = UInt(64.W)

  val mmcuActiveS1        = UInt(64.W)
  val mmcuActiveS2        = UInt(64.W)
  val mmcuActiveS3        = UInt(64.W)
  val mmcuBusyS1          = UInt(64.W)
  val mmcuBusyS2          = UInt(64.W)
  val mmcuBusyS3          = UInt(64.W)
  val gguActiveCycles     = UInt(64.W)
  val gguOverlappedCycles = UInt(64.W)

  val dramReadBeats       = UInt(64.W)
  val dramWriteBeats      = UInt(64.W)
  val dramStallCycles     = UInt(64.W)

  val fsdrQueries         = UInt(32.W)
  val fsdrHits            = UInt(32.W)
  val fsdrMisses          = UInt(32.W)
  val fsdrLocalRejects    = UInt(32.W)
  val fsdrCandsFull       = UInt(64.W)
  val fsdrCandsExec       = UInt(64.W)

  val saesTilesTotal      = UInt(32.W)
  val saesL0Tiles         = UInt(32.W)
  val saesL1Tiles         = UInt(32.W)
  val saesFullTiles       = UInt(32.W)
  val gaussiansBaseline   = UInt(32.W)
  val gaussiansEmitted    = UInt(32.W)
}

/** Raw Gaussian descriptor handed from S3/TileEngine to GGUArray. */
class RawGaussianDesc(p: ScarfParams) extends Bundle {
  val pixelX    = UInt(10.W)
  val pixelY    = UInt(10.W)
  val depth     = UInt(p.depthWidth.W) // Q8.8 unsigned depth
  val scaleX    = SInt(p.dataWidth.W)  // Q4.12
  val scaleY    = SInt(p.dataWidth.W)
  val scaleZ    = SInt(p.dataWidth.W)
  val quatW     = SInt(p.dataWidth.W)  // Q4.12 unit quaternion
  val quatX     = SInt(p.dataWidth.W)
  val quatY     = SInt(p.dataWidth.W)
  val quatZ     = SInt(p.dataWidth.W)
  val opacity   = SInt(p.dataWidth.W)  // Q4.12 logit
  val shDC      = Vec(3, SInt(p.dataWidth.W)) // Band 0 (RGB)
  val shBand1   = Vec(9, SInt(p.dataWidth.W)) // Band 1 (3 channels x 3 coeffs)
  val shBand2   = Vec(15, SInt(p.dataWidth.W)) // Band 2 (3 channels x 5 coeffs)
  val validMask = Bool()
}

/** Compact world-space Gaussian primitive emitted by GGUArray. */
class CompactGaussianOut(p: ScarfParams) extends Bundle {
  val pos        = Vec(3, SInt(p.accWidth.W))  // Q16.16 world position (x, y, z)
  val covUpper   = Vec(6, SInt(p.accWidth.W))  // Q16.16 symmetric upper-tri covariance
  val opacity    = UInt(p.dataWidth.W)         // Q0.15 activated opacity [0, 1]
  val shDC       = Vec(3, SInt(p.dataWidth.W)) // Band 0 unchanged
  val shBand1    = Vec(9, SInt(p.dataWidth.W)) // Rotated Band 1
  val shBand2    = Vec(15, SInt(p.dataWidth.W)) // Rotated Band 2
  val validMask  = Bool()
}
