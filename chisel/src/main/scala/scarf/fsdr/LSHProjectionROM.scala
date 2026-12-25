package scarf.fsdr

import scala.util.Random
import scarf.FixedPoint

/**
  * Seed-42 random hyperplane projection ROM for LSHHashUnit.
  *
  * Generates `rows` (K = 16) unit-L2-normalized Gaussian hyperplanes of length
  * `cols` (C = 128), quantized to signed Q1.14 (SInt(16.W)).
  * Using exact deterministic Scala math with fixed seed 42 guarantees 100%
  * reproducibility across Chisel RTL and Python golden verification.
  */
object LSHProjectionROM {
  val Seed: Long = 42L

  def generateQ1_14(rows: Int = 16, cols: Int = 128, seed: Long = Seed): Seq[Seq[Int]] = {
    val rng = new Random(seed)
    Seq.fill(rows) {
      val raw = Seq.fill(cols)(rng.nextGaussian())
      val norm = math.sqrt(raw.map(v => v * v).sum)
      raw.map(v => FixedPoint.doubleToQ1_14(v / norm))
    }
  }

  def generateDoubles(rows: Int = 16, cols: Int = 128, seed: Long = Seed): Seq[Seq[Double]] = {
    val rng = new Random(seed)
    Seq.fill(rows) {
      val raw = Seq.fill(cols)(rng.nextGaussian())
      val norm = math.sqrt(raw.map(v => v * v).sum)
      raw.map(v => v / norm)
    }
  }
}
