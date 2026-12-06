import type { Drives } from './data'

type Offense = Drives[string]['offenses'][string]

// Small seeded generator so a replay is reproducible and testable.
export function rng(seed: number) {
  let a = seed >>> 0
  return () => {
    a = (a + 0x6d2b79f5) >>> 0
    let t = a
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

export interface SimDrive {
  outcome: string
  /** yards to the end zone after each play, starting at the first entry (own 25 = 75) */
  path: number[]
  points: number
}

const POINTS: Record<string, number> = { TD: 7, FG: 3 }

/**
 * One drive: the OUTCOME is drawn from the model's outcome rates for this offense (those rates come from the simulated drives in
 * the forecast file). The yard-by-yard path between the 25 and the finishing spot is illustrative: it is shaped to reach the
 * drawn outcome in about the model's mean number of plays, it is not a simulated play sequence.
 */
export function sampleDrive(o: Offense, seed: number): SimDrive {
  const r = rng(seed)
  const entries = Object.entries(o.outcomes)
  const total = entries.reduce((s, [, p]) => s + p, 0)
  let u = r() * total
  let outcome = entries[0][0]
  for (const [k, p] of entries) {
    if ((u -= p) <= 0) {
      outcome = k
      break
    }
  }
  const start = 75
  const plays = Math.max(2, Math.round(o.plays_per_drive + (r() - 0.5) * 4))
  let end: number
  if (outcome === 'TD') end = 0
  else if (outcome === 'FG' || outcome === 'Missed FG') end = 18 + r() * 14
  else end = Math.max(30, start - Math.max(3, o.yards_per_drive * (0.5 + r())))
  const path = [start]
  for (let i = 1; i <= plays; i++) {
    const frac = i / plays
    const noise = i === plays ? 0 : (r() - 0.5) * 6
    path.push(Math.max(0, Math.min(99, start + (end - start) * frac + noise)))
  }
  return { outcome, path, points: POINTS[outcome] ?? 0 }
}
