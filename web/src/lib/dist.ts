// Distribution math for the Outcome Field. The forecast file stores, per player, a 24-bin histogram of simulated PPR points
// CONDITIONAL on playing (range 0..histMax, the 99.5th percentile) and a learned P(active). The real unconditional distribution
// is therefore: mass (1 - pActive) at exactly 0 points, plus pActive * the conditional histogram. Nothing here is decorative.

export interface Dist {
  hist: number[]
  histMax: number
  pActive: number
}

export const binWidth = (d: Dist) => d.histMax / d.hist.length

/** P(points >= t | plays), linear inside a bin. Mass above histMax (about 0.5%) is ignored, so the tail is a lower bound. */
export function condSurvival(d: Dist, t: number): number {
  const total = d.hist.reduce((a, b) => a + b, 0)
  if (total <= 0) return 0
  if (t <= 0) return 1
  if (t >= d.histMax) return 0
  const w = binWidth(d)
  const i = Math.min(d.hist.length - 1, Math.floor(t / w))
  let above = 0
  for (let k = i + 1; k < d.hist.length; k++) above += d.hist[k]
  above += d.hist[i] * (1 - (t / w - i))
  return above / total
}

/** Unconditional P(points >= t): zero when inactive. For t <= 0 this is 1 by definition. */
export const probAtLeast = (d: Dist, t: number) => (t <= 0 ? 1 : d.pActive * condSurvival(d, t))

/**
 * Column probabilities for the field: index 0 is the "does not play" spike (exactly 0 points), indices 1..n are the bins.
 * They sum to 1.
 */
export function columnMass(d: Dist): number[] {
  const total = d.hist.reduce((a, b) => a + b, 0)
  const bins = d.hist.map((h) => (total > 0 ? (d.pActive * h) / total : 0))
  return [1 - d.pActive, ...bins]
}

/** Heights in rows (the tallest column gets `rows`). */
export function columnHeights(d: Dist, rows: number): number[] {
  const m = columnMass(d)
  const mx = Math.max(...m, 1e-9)
  return m.map((v) => (v / mx) * rows)
}

/** Points value at the centre of bin k (1-based column index). */
export const binCenter = (d: Dist, col: number) => (col - 0.5) * binWidth(d)
