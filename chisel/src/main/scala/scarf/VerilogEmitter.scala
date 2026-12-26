package scarf

import circt.stage.ChiselStage

/**
  * VerilogEmitter — Emits synthesizable SystemVerilog for ScarfTop (or ScarfFpgaTop).
  *
  * Usage:
  *   sbt "runMain scarf.VerilogEmitter"                                 # Single-file ScarfTop.sv -> generated/
  *   sbt "runMain scarf.VerilogEmitter --split --out generated_split"   # Per-module SV files for DC / Vivado
  *   sbt "runMain scarf.VerilogEmitter --fsdr-cache 64 --out generated_c64"
  *   sbt "runMain scarf.VerilogEmitter --fpga --split --out generated_fpga"
  */
object VerilogEmitter extends App {
  var outDir: String = "generated"
  var fsdrEntries: Int = ScarfParams.default.fsdrCacheEntries
  var peSize: Int = ScarfParams.default.peArraySize
  var splitVerilog: Boolean = false
  var fpgaMode: Boolean = false

  var i = 0
  while (i < args.length) {
    args(i) match {
      case "--out" if i + 1 < args.length =>
        outDir = args(i + 1); i += 2
      case "--fsdr-cache" if i + 1 < args.length =>
        fsdrEntries = args(i + 1).toInt; i += 2
      case "--pe-size" if i + 1 < args.length =>
        peSize = args(i + 1).toInt; i += 2
      case "--split" =>
        splitVerilog = true; i += 1
      case "--fpga" =>
        fpgaMode = true; i += 1
      case _ =>
        i += 1
    }
  }

  val baseParams = if (fpgaMode) {
    // Full-scale 48x48 Virtex UltraScale+ (VCU118) SoC configuration:
    // Matches paper ASIC 48x48 MMCU + 448 KB BRAM, with 1 pipelined II=1 GGUPE
    // (100% identical cycle-for-cycle throughput, fits comfortably in XCVU9P DSPs).
    ScarfParams.default.copy(
      peArraySize = peSize,
      gguPECount = 1,
      fsdrCacheEntries = fsdrEntries,
      weightBufferBytes = 128 * 1024,
      featureBufferBytes = 256 * 1024,
      tileBufferBytes = 64 * 1024,
    )
  } else {
    ScarfParams.default.copy(
      peArraySize = peSize,
      fsdrCacheEntries = fsdrEntries,
    )
  }

  val firtoolOpts = Array(
    "--lowering-options=disallowLocalVariables,disallowPackedArrays",
    "--disable-all-randomization",
    "--strip-debug-info",
  )

  println(s"[SCARF] Emitting ${if (fpgaMode) "FPGA" else "ASIC"} SystemVerilog " +
    s"(PE=${baseParams.peArraySize}x${baseParams.peArraySize}, " +
    s"FSDR_CAM=${baseParams.fsdrCacheEntries}, split=$splitVerilog) -> $outDir/")

  if (splitVerilog) {
    import chisel3.stage.ChiselGeneratorAnnotation
    import circt.stage.FirtoolOption
    val annos = Seq(
      ChiselGeneratorAnnotation(() => if (fpgaMode) new ScarfFpgaTop(baseParams) else new ScarfTop(baseParams)),
      FirtoolOption("--split-verilog"),
      FirtoolOption(s"-o=$outDir"),
    ) ++ firtoolOpts.map(FirtoolOption(_))
    (new ChiselStage).execute(Array("--target", "systemverilog"), annos)
  } else {
    ChiselStage.emitSystemVerilogFile(
      if (fpgaMode) new ScarfFpgaTop(baseParams) else new ScarfTop(baseParams),
      Array("--target-dir", outDir),
      firtoolOpts,
    )
  }
  println(s"[SCARF] Done: $outDir/")
}
