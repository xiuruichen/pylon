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

/** Grid step in points for pmfs below (half a point is finer than any forecast difference is meaningful). */
export const GRID = 0.5

/** Probability mass on a points grid: index i holds the mass of points near i * GRID. The "does not play" spike sits at index 0. */
export function pmf(d: Dist, n: number): number[] {
  const out = new Array<number>(n).fill(0)
  out[0] += 1 - d.pActive
  const total = d.hist.reduce((a, b) => a + b, 0)
  if (total <= 0) return out
  const w = binWidth(d)
  d.hist.forEach((h, k) => {
    const m = (d.pActive * h) / total
    if (m <= 0) return
    // spread the bin's mass uniformly over [lo, hi), each grid cell getting its share by overlap (so odd bin widths do not alias into spikes)
    const lo = k * w
    const hi = (k + 1) * w
    const i0 = Math.max(0, Math.floor(lo / GRID))
    const i1 = Math.min(n - 1, Math.max(i0, Math.ceil(hi / GRID) - 1))
    for (let i = i0; i <= i1; i++) {
      const ov = Math.min(hi, (i + 1) * GRID) - Math.max(lo, i * GRID)
      if (ov > 0) out[i] += (m * ov) / w
    }
  })
  return out
}

/** P(A scores more than B), ties split evenly. Treats the two players as independent (same-game correlation is not modelled). */
export function pBeats(a: Dist, b: Dist): number {
  const n = Math.ceil(Math.max(a.histMax, b.histMax) / GRID) + 2
  const pa = pmf(a, n)
  const pb = pmf(b, n)
  let below = 0 // P(B strictly below cell i)
  let p = 0
  for (let i = 0; i < n; i++) {
    p += pa[i] * (below + 0.5 * pb[i])
    below += pb[i]
  }
  return p
}

/** Distribution of a sum of independent players (a lineup): convolution of the grid pmfs. Returns masses on the same grid. */
export function lineupPmf(ds: Dist[]): number[] {
  let acc = [1]
  for (const d of ds) {
    const p = pmf(d, Math.ceil(d.histMax / GRID) + 2)
    const next = new Array<number>(acc.length + p.length - 1).fill(0)
    for (let i = 0; i < acc.length; i++) {
      if (acc[i] === 0) continue
      for (let j = 0; j < p.length; j++) next[i + j] += acc[i] * p[j]
    }
    acc = next
  }
  return acc
}

/** P(lineup total >= t) from a pmf on the grid. */
export const pmfAtLeast = (m: number[], t: number) => m.reduce((s, v, i) => (i * GRID >= t ? s + v : s), 0)

/** Mean of the pmf in points. */
export const pmfMean = (m: number[]) => m.reduce((s, v, i) => s + v * i * GRID, 0)
