import { describe, expect, it } from 'vitest'
import { GAP_PER_DOT, meanAbsGap } from './calibration'
import { ACTIONS, bestAction, bestValue, fieldLabel } from './decide'
import { rng, sampleDrive } from './drive'

const offense = {
  team: 'AAA', opp: 'BBB', pass_rate: 0.6, outcomes: { TD: 0.2, FG: 0.15, 'Missed FG': 0.02, Punt: 0.45, Turnover: 0.12, Downs: 0.06 },
  pts_per_drive: 1.8, plays_per_drive: 6, yards_per_drive: 30, drives_per_game: 10, target_pts: 20,
}

describe('drive replay', () => {
  it('is reproducible for a seed and different across seeds', () => {
    expect(sampleDrive(offense, 7)).toEqual(sampleDrive(offense, 7))
    const outs = new Set(Array.from({ length: 60 }, (_, s) => sampleDrive(offense, s).outcome))
    expect(outs.size).toBeGreaterThan(2)
  })
  it('draws outcomes at the model rates (within sampling error) and scores touchdowns and field goals', () => {
    const n = 4000
    const counts: Record<string, number> = {}
    let td = 0
    for (let s = 0; s < n; s++) {
      const d = sampleDrive(offense, s + 1000)
      counts[d.outcome] = (counts[d.outcome] ?? 0) + 1
      if (d.outcome === 'TD') {
        td += 1
        expect(d.points).toBe(7)
        expect(d.path.at(-1)).toBe(0)
      }
      expect(d.path.every((y) => y >= 0 && y <= 99)).toBe(true)
    }
    expect(Math.abs(counts.Punt / n - 0.45)).toBeLessThan(0.03)
    expect(Math.abs(td / n - 0.2)).toBeLessThan(0.03)
  })
  it('rng is uniform on [0,1)', () => {
    const r = rng(1)
    const xs = Array.from({ length: 2000 }, () => r())
    expect(Math.min(...xs)).toBeGreaterThanOrEqual(0)
    expect(Math.max(...xs)).toBeLessThan(1)
    expect(Math.abs(xs.reduce((a, b) => a + b, 0) / xs.length - 0.5)).toBeLessThan(0.03)
  })
})

describe('fourth-down helpers', () => {
  it('picks the best available action and ignores unavailable ones', () => {
    expect(bestAction([0.5, null, -0.2])).toBe(0)
    expect(bestAction([-1, null, -0.2])).toBe(2)
    expect(bestValue([0.1, 0.9, null])).toBe(0.9)
    expect(ACTIONS[bestAction([-1, 0.4, -0.2])]).toBe('Field goal')
  })
  it('labels field position from yards to the end zone', () => {
    expect(fieldLabel(99)).toBe('own 1')
    expect(fieldLabel(45)).toBe('opp 45')
    expect(fieldLabel(50)).toBe('opp 50')
  })
})

describe('calibration', () => {
  it('mean absolute gap is size-weighted and zero for a calibrated model', () => {
    expect(meanAbsGap([{ pred: 0.3, obs: 0.3, n: 100 }])).toBe(0)
    expect(meanAbsGap([{ pred: 0.5, obs: 0.6, n: 100 }, { pred: 0.5, obs: 0.5, n: 300 }])).toBeCloseTo(0.025, 12)
    expect(GAP_PER_DOT).toBe(0.005)
  })
})
