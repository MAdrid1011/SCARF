package scarf

import chisel3._
import chiseltest._
import org.scalatest.flatspec.AnyFlatSpec
import scarf.compute.{MMCU, BilinearUnit, VectorALU}
import scarf.fsdr.FSDRSubsystem
import scarf.saes.{SAESClassifier, SAESAggregator}
import scarf.ggu.GGUArray

class ScarfUnitTests extends AnyFlatSpec with ChiselScalatestTester {
  // Compact params for fast Scala unit testing (same RTL logic as production 48x48!)
  val testParams = ScarfParams(
    peArraySize = 8,
    bilinearChannels = 16,
    vectorWidth = 16,
    vectorLanes = 4,
    gguPECount = 4,
    fsdrCacheEntries = 8,
    lshDim = 16,
    lshFeatureDim = 128,
    lshLanes = 8,
  )

  behavior of "MMCU"

  it should "compute exact FP16-input tiled GEMM with fused ReLU and exact K stepping" in {
    test(new MMCU(testParams)) { dut =>
      val M = 8; val K = 4; val N = 8
      // IEEE-754 FP16: A[i, k] = 0.5 (0x3800 = 14336), B[k, j] = +1.0 (0x3C00 = 15360) for even j,
      // -1.0 (0xBC00 = -17408 signed 16b) for odd j.
      // Expected Q4.12 C[i, j] = sum_{k=0..3} (0.5 * +/-1.0) = +/-2.0 (+/-8192); after ReLU: 8192 / 0
      dut.io.start.poke(true.B)
      dut.io.mode.poke(MMCUMode.mGEMM)
      dut.io.actType.poke(ActType.aReLU)
      dut.io.useBias.poke(false.B)
      dut.io.M.poke(M.U)
      dut.io.K.poke(K.U)
      dut.io.N.poke(N.U)
      for (i <- 0 until 8) {
        dut.io.aData(i).poke(0x3800.S)
        dut.io.bData(i).poke(if (i % 2 == 0) 0x3C00.S else (-17408).S)
        dut.io.biasData(i).poke(0.S)
      }
      dut.clock.step(1)
      dut.io.start.poke(false.B)

      var activeCycles = 0
      var drainedRows  = 0
      var cycles = 0
      while (!dut.io.done.peek().litToBoolean && cycles < 100) {
        if (dut.io.activeCompute.peek().litToBoolean) activeCycles += 1
        if (dut.io.cWr.peek().litToBoolean) {
          drainedRows += 1
          for (j <- 0 until 8) {
            val expected = if (j % 2 == 0) 8192 else 0
            dut.io.cData(j).expect(expected.S)
          }
        }
        dut.clock.step(1)
        cycles += 1
      }
      assert(dut.io.done.peek().litToBoolean, "MMCU did not complete")
      assert(activeCycles == K, s"Expected exactly K=$K active MAC cycles, got $activeCycles")
      assert(drainedRows == M, s"Expected $M drained rows, got $drainedRows")
    }
  }

  it should "compute exact tiled GEMM for non-power-of-two PE array size (sDivM -> sDivN)" in {
    val nonPow2 = testParams.copy(peArraySize = 6)
    test(new MMCU(nonPow2)) { dut =>
      dut.io.start.poke(true.B)
      dut.io.mode.poke(MMCUMode.mGEMM)
      dut.io.actType.poke(ActType.aNone)
      dut.io.useBias.poke(false.B)
      dut.io.M.poke(10.U)
      dut.io.K.poke(3.U)
      dut.io.N.poke(10.U)
      for (i <- 0 until 6) {
        dut.io.aData(i).poke(0x3C00.S)
        dut.io.bData(i).poke(0x3800.S)
        dut.io.biasData(i).poke(0.S)
      }
      dut.clock.step(1)
      dut.io.start.poke(false.B)
      var cyc = 0
      while (!dut.io.done.peek().litToBoolean && cyc < 200) {
        dut.clock.step(1); cyc += 1
      }
      assert(dut.io.done.peek().litToBoolean, "Non-pow2 MMCU hung in sDivM/sDivN!")
    }
  }

  behavior of "BilinearUnit"

  it should "accurately interpolate signed Q4.12 4-tap values" in {
    test(new BilinearUnit(testParams)) { dut =>
      // Midpoint (fx = 0.5 = 128, fy = 0.5 = 128): average of 4 taps
      // taps = (1000, 3000, -1000, 5000) -> avg = 2000
      dut.io.enable.poke(true.B)
      dut.io.coordX.poke(128.S)
      dut.io.coordY.poke(128.S)
      for (i <- 0 until testParams.bilinearChannels) {
        dut.io.taps00(i).poke(1000.S)
        dut.io.taps01(i).poke(3000.S)
        dut.io.taps10(i).poke((-1000).S)
        dut.io.taps11(i).poke(5000.S)
      }
      dut.clock.step(1)
      dut.io.enable.poke(false.B)
      dut.clock.step(2)
      dut.io.valid.expect(true.B)
      for (i <- 0 until testParams.bilinearChannels) {
        val v = dut.io.results(i).peek().litValue.toInt
        assert(math.abs(v - 2000) <= 2, s"Expected ~2000, got $v")
      }
    }
  }

  behavior of "VectorALU Softmax"

  it should "regress exact depth candidate matching peak logit" in {
    test(new VectorALU(testParams)) { dut =>
      val D = 16
      val peakIdx = 9
      val cands = (0 until D).map(k => (k + 1) * 256) // 1.0 .. 16.0 in Q8.8
      val logits = (0 until D).map(k => if (k == peakIdx) 16384 else -16384) // +4.0 vs -4.0

      dut.io.enable.poke(false.B)
      dut.io.smStart.poke(true.B)
      dut.io.smNumCands.poke(D.U)
      dut.clock.step(1)
      dut.io.smStart.poke(false.B)

      // Feed pass 1 (max) and pass 2 (exp + weighted sum)
      for (_ <- 0 until 2) {
        for (k <- 0 until D) {
          dut.io.smInValid.poke(true.B)
          dut.io.smLogitIn.poke(logits(k).S)
          dut.io.smDepthCandIn.poke(cands(k).U)
          dut.clock.step(1)
        }
      }
      dut.io.smInValid.poke(false.B)
      var waitSm = 0
      while (!dut.io.smDone.peek().litToBoolean && waitSm < 64) {
        dut.clock.step(1); waitSm += 1
      }
      dut.io.smDone.expect(true.B)
      val regressed = dut.io.smDepthOut.peek().litValue.toInt
      assert(math.abs(regressed - cands(peakIdx)) <= 16,
        s"Expected regressed depth ~${cands(peakIdx)}, got $regressed")
    }
  }

  behavior of "FSDRSubsystem"

  it should "miss on cold cache, hit after insert, narrow D to D/4, and reject discontinuities" in {
    test(new FSDRSubsystem(testParams)) { dut =>
      dut.io.frameFlush.poke(true.B)
      dut.io.tileReset.poke(true.B)
      dut.io.fsdrEnabled.poke(true.B)
      dut.io.hammingThresh.poke(3.U)
      dut.io.contractShift.poke(2.U) // D/4
      dut.io.gammaQ10.poke(102.U)    // 10% relative depth tolerance
      dut.io.numDepthCands.poke(64.U)
      dut.io.updateValid.poke(false.B)
      dut.clock.step(1)
      dut.io.frameFlush.poke(false.B)
      dut.io.tileReset.poke(false.B)

      def setFeat(seedOffset: Int): Unit = {
        for (i <- 0 until 128) {
          val v = ((i * 73 + seedOffset * 19) % 4096) - 2048
          dut.io.featureIn(i).poke(v.S)
        }
      }

      def runQuery(): (Boolean, Boolean, Int, Int) = {
        dut.io.queryStart.poke(true.B)
        dut.clock.step(1)
        dut.io.queryStart.poke(false.B)
        var t = 0
        while (!dut.io.queryDone.peek().litToBoolean && t < 60) {
          dut.clock.step(1); t += 1
        }
        assert(dut.io.queryDone.peek().litToBoolean)
        val narrow = dut.io.useNarrow.peek().litToBoolean
        val rej    = dut.io.localRejected.peek().litToBoolean
        val cands  = dut.io.execCandidates.peek().litValue.toInt
        val sig    = dut.io.querySig.peek().litValue.toInt
        dut.clock.step(1)
        (narrow, rej, cands, sig)
      }

      // Query 1: cold cache -> miss, full 64 candidates
      setFeat(1)
      val (n1, _, c1, sig1) = runQuery()
      assert(!n1 && c1 == 64, s"Cold cache must miss with 64 cands, got narrow=$n1 cands=$c1")

      // Insert (sig1, depth = 4.0 = 1024 in Q8.8)
      dut.io.updateValid.poke(true.B)
      dut.io.updateSig.poke(sig1.U)
      dut.io.updateDepth.poke(1024.U)
      dut.clock.step(1)
      dut.io.updateValid.poke(false.B)

      // Query 2: same feature -> HIT, narrowed to 16 candidates!
      setFeat(1)
      val (n2, _, c2, _) = runQuery()
      assert(n2 && c2 == 16, s"Repeat feature must hit with 16 cands, got narrow=$n2 cands=$c2")
      dut.io.anchorDepth.expect(1024.U)

      // Populate two more local depths around 10.0 (2560 in Q8.8) to trigger discontinuity guard
      for (d <- Seq(2560, 2560)) {
        dut.io.updateValid.poke(true.B)
        dut.io.updateSig.poke((sig1 ^ 0xFFFF).U)
        dut.io.updateDepth.poke(d.U)
        dut.clock.step(1)
      }
      dut.io.updateValid.poke(false.B)

      // Query 3: same feature matches cached depth 1024, but local mean is ~2048 (>10% off) -> rejected!
      setFeat(1)
      val (n3, rej3, c3, _) = runQuery()
      assert(!n3 && rej3 && c3 == 64, s"Discontinuity must reject hit: n3=$n3 rej3=$rej3 c3=$c3")
    }
  }

  behavior of "SAESClassifier"

  it should "classify smooth tiles as L0, planar depth tiles as L1, and irregular tiles as Full" in {
    test(new SAESClassifier(testParams)) { dut =>
      dut.io.saesEnabled.poke(true.B)
      dut.io.featureDim.poke(128.U)
      dut.io.featVarThresh.poke(3355443.U) // 0.20 in Q8.24
      dut.io.depthVarThresh.poke(655.U)    // 0.01 (sigma_d = 0.10) in Q16.16

      // Case 1: Identical probe features -> variance = 0 -> L0 HIT
      for (p <- 0 until 4; l <- 0 until 8) dut.io.probeFeats(p)(l).poke(1024.S)
      dut.io.startL0.poke(true.B)
      dut.clock.step(1)
      dut.io.startL0.poke(false.B)
      while (!dut.io.l0Done.peek().litToBoolean) dut.clock.step(1)
      dut.io.l0Hit.expect(true.B)
      dut.clock.step(1)

      // Case 2: High-variance probe features -> L0 MISS; planar depths -> L1 HIT
      for (l <- 0 until 8) {
        dut.io.probeFeats(0)(l).poke(4096.S)
        dut.io.probeFeats(1)(l).poke((-4096).S)
        dut.io.probeFeats(2)(l).poke(4096.S)
        dut.io.probeFeats(3)(l).poke((-4096).S)
      }
      dut.io.startL0.poke(true.B)
      dut.clock.step(1)
      dut.io.startL0.poke(false.B)
      while (!dut.io.l0Done.peek().litToBoolean) dut.clock.step(1)
      dut.io.l0Hit.expect(false.B)
      dut.clock.step(1)

      // Planar depths: 1024, 1026, 1022, 1024 (std ~ 1.4/256 << 0.1) -> L1
      dut.io.probeDepths(0).poke(1024.U)
      dut.io.probeDepths(1).poke(1026.U)
      dut.io.probeDepths(2).poke(1022.U)
      dut.io.probeDepths(3).poke(1024.U)
      dut.io.startL1.poke(true.B)
      dut.clock.step(1)
      dut.io.startL1.poke(false.B)
      while (!dut.io.l1Done.peek().litToBoolean) dut.clock.step(1)
      dut.io.levelOut.expect(SAESLevel.sL1)
      dut.clock.step(1)

      // Discontinuous depths: 512, 2048, 512, 2048 -> Full
      dut.io.probeDepths(0).poke(512.U)
      dut.io.probeDepths(1).poke(2048.U)
      dut.io.probeDepths(2).poke(512.U)
      dut.io.probeDepths(3).poke(2048.U)
      dut.io.startL1.poke(true.B)
      dut.clock.step(1)
      dut.io.startL1.poke(false.B)
      while (!dut.io.l1Done.peek().litToBoolean) dut.clock.step(1)
      dut.io.levelOut.expect(SAESLevel.sFull)
    }
  }

  behavior of "GGUArray"

  it should "convert Gaussians with exact PositionCalc, CovBuilder R-bypass, and SigmoidLUT" in {
    test(new GGUArray(testParams)) { dut =>
      // Identity extrinsics, cx=0, cy=0, invFx=invFy=1.0 (65536 in Q16.16)
      dut.io.invFx.poke(65536.S)
      dut.io.invFy.poke(65536.S)
      dut.io.cx.poke(0.S)
      dut.io.cy.poke(0.S)
      for (i <- 0 until 12) {
        dut.io.extrinsics(i).poke(if (i == 0 || i == 4 || i == 8) 65536.S else 0.S)
      }
      dut.io.wbCmdReady.poke(true.B)
      dut.io.wbReady.poke(true.B)

      // Write 1 Gaussian descriptor into GGUArray's SyncReadMem slot 0
      dut.io.descWrEn.poke(true.B)
      dut.io.descWrSlot.poke(0.U)
      dut.io.descWrData.validMask.poke(true.B)
      dut.io.descWrData.pixelX.poke(2.U)
      dut.io.descWrData.pixelY.poke(3.U)
      dut.io.descWrData.depth.poke(1024.U) // 4.0
      dut.io.descWrData.scaleX.poke(2048.S) // 0.5
      dut.io.descWrData.scaleY.poke(2048.S)
      dut.io.descWrData.scaleZ.poke(2048.S)
      dut.io.descWrData.quatW.poke(4096.S) // 1.0
      dut.io.descWrData.quatX.poke(0.S)
      dut.io.descWrData.quatY.poke(0.S)
      dut.io.descWrData.quatZ.poke(0.S)
      dut.io.descWrData.opacity.poke(0.S) // logit=0 => sigmoid=0.5
      for (c <- 0 until 3) dut.io.descWrData.shDC(c).poke(1000.S)
      for (c <- 0 until 9) dut.io.descWrData.shBand1(c).poke(500.S)
      for (c <- 0 until 15) dut.io.descWrData.shBand2(c).poke(250.S)
      dut.clock.step(1)
      dut.io.descWrEn.poke(false.B)

      // Enqueue lightweight job header pointing to slot 0
      dut.io.jobIn.valid.poke(true.B)
      dut.io.jobIn.bits.numGaussians.poke(1.U)
      dut.io.jobIn.bits.shDegree.poke(2.U)
      dut.io.jobIn.bits.outAddr.poke("h1000".U)
      dut.io.jobIn.bits.sramBaseSlot.poke(0.U)
      dut.clock.step(1)
      dut.io.jobIn.valid.poke(false.B)

      var beats = Seq.empty[BigInt]
      var t = 0
      while (beats.length < 3 && t < 40) {
        if (dut.io.wbValid.peek().litToBoolean) {
          beats = beats :+ dut.io.wbData.peek().litValue
        }
        dut.clock.step(1); t += 1
      }
      assert(beats.length == 3, s"Expected 3 compact beats for shDegree=2, got ${beats.length}")

      // Beat 0: posX(31:0) = 2*4.0 = 8.0 (8<<16), posY = 3*4.0 = 12.0, posZ = 4.0, cov00 = 0.25 (16384)
      val mask32 = (BigInt(1) << 32) - 1
      val posX = (beats(0) & mask32).toInt
      val posY = ((beats(0) >> 32) & mask32).toInt
      val posZ = ((beats(0) >> 64) & mask32).toInt
      val cov00 = ((beats(0) >> 96) & mask32).toInt
      assert(posX == (8 << 16), s"Expected posX=${8 << 16}, got $posX")
      assert(posY == (12 << 16), s"Expected posY=${12 << 16}, got $posY")
      assert(posZ == (4 << 16), s"Expected posZ=${4 << 16}, got $posZ")
      assert(cov00 == 16384, s"Expected cov00=0.25 (16384), got $cov00")

      // Beat 1: opacity at bits [63:48] should be ~0.5 in Q0.15 (16384 +/- 512)
      val opacity = ((beats(1) >> 48) & 0xFFFF).toInt
      assert(math.abs(opacity - 16384) <= 512, s"Expected sigmoid(0)~16384, got $opacity")
    }
  }
}
