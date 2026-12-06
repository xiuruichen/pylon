export interface CalBin {
  pred: number
  obs: number
  n: number
}

/** One dot in the calibration landscape is this much probability (half a percentage point). */
export const GAP_PER_DOT = 0.005

/** Weighted mean absolute calibration gap: the number the landscape's height summarises. */
export const meanAbsGap = (bins: CalBin[]) => {
  const n = bins.reduce((s, b) => s + b.n, 0)
  return n ? bins.reduce((s, b) => s + b.n * Math.abs(b.obs - b.pred), 0) / n : 0
}
