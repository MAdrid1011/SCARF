package scarf.fsdr

import chisel3._
import chisel3.util._
import scarf.ScarfParams

/**
  * FSDRCache — Semantic Content-Addressable Memory (CAM) with Exact Rank-LRU.
  *
  * Architecture (Section IV-B & Fig. 6):
  *   - Parameterizable N-entry CAM (default 32; supports 8, 16, 32, 64, 128 for
  *     sensitivity studies).
  *   - Each entry stores (valid[1], signature[16], depth[16], lruRank[log2(N)]).
  *   - Cycle 1 (lookup): N-way parallel XOR + PopCount + balanced min-selector tree.
  *   - Cycle 2 (decide): compare min Hamming distance against tau_h, output cached
  *     depth anchor d_c, and update exact LRU ranks.
  *   - Exact rank-based LRU: rank 0 = most recently used, rank N-1 = least recently
  *     used. Immune to timer wraparound bugs!
  *   - Frame flush: clears all valid bits in 1 cycle at start of every frame.
  */
class FSDRCache(p: ScarfParams) extends Module {
  val numEntries = p.fsdrCacheEntries
  val sigWidth   = p.lshDim
  val idxWidth   = log2Ceil(numEntries)

  val io = IO(new Bundle {
    val flush         = Input(Bool())

    // Associative lookup port (2-cycle pipelined: lookupEn -> valid next cycle)
    val lookupEn      = Input(Bool())
    val lookupSig     = Input(UInt(sigWidth.W))
    val hammingThresh = Input(UInt(5.W))

    val lookupValid   = Output(Bool())
    val hit           = Output(Bool())
    val hitDepth      = Output(UInt(p.depthWidth.W))
    val hitHamming    = Output(UInt(5.W))

    // Cache update / insertion port
    val insertEn      = Input(Bool())
    val insertSig     = Input(UInt(sigWidth.W))
    val insertDepth   = Input(UInt(p.depthWidth.W))

    val occupancy     = Output(UInt(log2Ceil(numEntries + 1).W))
  })

  val validVec = RegInit(VecInit(Seq.fill(numEntries)(false.B)))
  val sigVec   = RegInit(VecInit(Seq.fill(numEntries)(0.U(sigWidth.W))))
  val depthVec = RegInit(VecInit(Seq.fill(numEntries)(0.U(p.depthWidth.W))))
  // Exact LRU rank: 0 = MRU, numEntries - 1 = LRU
  val rankVec  = RegInit(VecInit((0 until numEntries).map(_.U(idxWidth.W))))

  // ── Stage 1 (pipelined): Parallel XOR-PopCount -> Register ──
  // Breaks 32-way PopCount + min-selector critical path cleanly for 1 GHz in 28 nm!
  val distsComb = VecInit((0 until numEntries).map(i => HammingDistance(io.lookupSig, sigVec(i))))
  val p1Valid   = RegNext(io.lookupEn && !io.flush, false.B)
  val p1Dists   = RegEnable(distsComb, VecInit(Seq.fill(numEntries)(16.U(5.W))), io.lookupEn)
  val p1Valids  = RegEnable(validVec, VecInit(Seq.fill(numEntries)(false.B)), io.lookupEn)
  val p1Thresh  = RegEnable(io.hammingThresh, 3.U(5.W), io.lookupEn)

  // ── Stage 2: Balanced Binary Min-Selector Tree (1 GHz pipelined for N >= 64!) ──
  // Depth = log2(N): <=5 levels (N<=32) fits in 1 cycle @ 1 GHz; N=64 inserts 1 mid-tree
  // pipeline reg (+1 cyc access overhead), N=128 inserts 2 mid-tree regs (+2 cyc).
  private def treeMinStep(
      xs: Seq[(UInt, Bool, UInt)]
  ): Seq[(UInt, Bool, UInt)] = {
    xs.grouped(2).map {
      case Seq(a, b) =>
        val (dA, vA, iA) = a
        val (dB, vB, iB) = b
        val aWins = vA && (!vB || dA <= dB)
        (Mux(aWins, dA, dB), vA || vB, Mux(aWins, iA, iB))
      case Seq(a) => a
    }.toSeq
  }

  private def treeMinPipelined(
      xs: Seq[(UInt, Bool, UInt)],
      vld: Bool,
      thr: UInt,
      level: Int = 0,
  ): ((UInt, Bool, UInt), Bool, UInt) = {
    if (xs.length == 1) (xs.head, vld, thr)
    else {
      val next = treeMinStep(xs)
      val needPipe = (numEntries >= 64 && level == 3) || (numEntries >= 128 && level == 5)
      if (needPipe) {
        val pipeXs = next.map { case (d, v, i) =>
          (RegEnable(d, 0.U(5.W), vld), RegEnable(v, false.B, vld), RegEnable(i, 0.U(idxWidth.W), vld))
        }
        val pipeVld = RegNext(vld && !io.flush, false.B)
        val pipeThr = RegEnable(thr, 3.U(5.W), vld)
        treeMinPipelined(pipeXs, pipeVld, pipeThr, level + 1)
      } else {
        treeMinPipelined(next, vld, thr, level + 1)
      }
    }
  }

  val candidates = (0 until numEntries).map(i => (p1Dists(i), p1Valids(i), i.U(idxWidth.W)))
  val ((bestDist, bestValid, bestIdx), treeOutVld, treeOutThr) =
    treeMinPipelined(candidates, p1Valid, p1Thresh)

  // Register Stage-2 tree outputs -> Stage-3 threshold check & hit outputs
  val s1Valid    = RegNext(treeOutVld && !io.flush, false.B)
  val s1Dist     = RegEnable(bestDist, 0.U(5.W), treeOutVld)
  val s1BestVal  = RegEnable(bestValid, false.B, treeOutVld)
  val s1BestIdx  = RegEnable(bestIdx, 0.U(idxWidth.W), treeOutVld)
  val s1Thresh   = RegEnable(treeOutThr, 3.U(5.W), treeOutVld)

  val isHit = s1Valid && s1BestVal && (s1Dist <= s1Thresh)

  io.lookupValid := s1Valid
  io.hit         := isHit
  io.hitDepth    := Mux(isHit, depthVec(s1BestIdx), 0.U)
  io.hitHamming  := s1Dist
  io.occupancy   := PopCount(validVec)

  // Helper: promote entry `targetIdx` to MRU (rank 0) while preserving exact total order
  private def promoteRank(targetIdx: UInt): Unit = {
    val oldRank = rankVec(targetIdx)
    for (i <- 0 until numEntries) {
      when(i.U === targetIdx) {
        rankVec(i) := 0.U
      }.elsewhen(rankVec(i) < oldRank) {
        rankVec(i) := rankVec(i) + 1.U
      }
    }
  }

  // ── Cache state updates (flush > insert > hit-LRU promotion) ──
  when(io.flush) {
    for (i <- 0 until numEntries) {
      validVec(i) := false.B
      rankVec(i)  := i.U
    }
  }.elsewhen(io.insertEn) {
    // 1. Check if exact signature already resident -> update in-place
    val exactMatches = VecInit((0 until numEntries).map(i => validVec(i) && sigVec(i) === io.insertSig))
    val hasExact     = exactMatches.asUInt.orR
    val exactIdx     = PriorityEncoder(exactMatches)

    // 2. Otherwise fill first empty slot
    val emptyMask    = VecInit(validVec.map(!_))
    val hasEmpty     = emptyMask.asUInt.orR
    val emptyIdx     = PriorityEncoder(emptyMask)

    // 3. Otherwise evict exact LRU entry (rank == numEntries - 1)
    val lruMask      = VecInit(rankVec.map(_ === (numEntries - 1).U))
    val lruIdx       = PriorityEncoder(lruMask)

    val writeIdx     = Mux(hasExact, exactIdx, Mux(hasEmpty, emptyIdx, lruIdx))
    validVec(writeIdx) := true.B
    sigVec(writeIdx)   := io.insertSig
    depthVec(writeIdx) := io.insertDepth
    promoteRank(writeIdx)
  }.elsewhen(isHit) {
    promoteRank(s1BestIdx)
  }
}
