import { describe, expect, it } from 'vitest'
import { binWidth, columnHeights, columnMass, condSurvival, probAtLeast } from './dist'

const d = { hist: [10, 20, 30, 40], histMax: 20, pActive: 0.8 }

describe('distribution math', () => {
  it('column mass sums to 1 and the spike is 1 - pActive', () => {
    const m = columnMass(d)
    expect(m.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 12)
    expect(m[0]).toBeCloseTo(0.2, 12)
  })
  it('survival is 1 at 0, 0 at the max, monotone, and interpolates inside a bin', () => {
    expect(condSurvival(d, 0)).toBe(1)
    expect(condSurvival(d, 20)).toBe(0)
    expect(binWidth(d)).toBe(5)
    expect(condSurvival(d, 10)).toBeCloseTo(0.7, 12) // bins 3 and 4 fully above: 70/100
    expect(condSurvival(d, 12.5)).toBeCloseTo((30 * 0.5 + 40) / 100, 12)
    let last = 1
    for (let t = 0; t <= 20; t += 0.5) {
      const s = condSurvival(d, t)
      expect(s).toBeLessThanOrEqual(last + 1e-12)
      last = s
    }
  })
  it('unconditional probability is scaled by pActive but is 1 at t <= 0', () => {
    expect(probAtLeast(d, 10)).toBeCloseTo(0.56, 12)
    expect(probAtLeast(d, 0)).toBe(1)
  })
  it('heights peak at the requested row count', () => {
    expect(Math.max(...columnHeights(d, 40))).toBeCloseTo(40, 12)
  })
})
