import { Suspense, lazy } from 'react'
import { useCapability } from '../lib/capability'
import type { Player } from '../lib/data'
import type { Dist } from '../lib/dist'
import { POSITION_COLOR, isPosition } from '../lib/positions'
import { FieldFlat } from './FieldFlat'
import { DotAssemble } from './ui'

const OutcomeField = lazy(() => import('../three/OutcomeField').then((m) => ({ default: m.OutcomeField })))

export const distOf = (p: Player): Dist => ({ hist: p.hist, histMax: p.hist_max, pActive: p.p_active })
export const accentOf = (p: Player) => (isPosition(p.pos) ? POSITION_COLOR[p.pos] : '#888')
export const bandOf = (p: Player) => {
  const b = p.band ?? {}
  return { lo50: b.lo50 ?? 0, hi50: b.hi50 ?? 0, lo80: b.lo80 ?? 0, hi80: b.hi80 ?? 0, lo90: b.lo90 ?? 0, hi90: b.hi90 ?? p.hist_max }
}

/** The Outcome Field: 3D when the device can take it, the flat dot-matrix twin otherwise. Same data either way. */
export function Field({ player, threshold, onThreshold }: { player: Player; threshold: number | null; onThreshold: (t: number | null) => void }) {
  const cap = useCapability()
  const props = { dist: distOf(player), accent: accentOf(player), band: bandOf(player), stack: player.stack, consensus: player.ecr_pts, threshold, onThreshold }
  if (!cap.rich) return <FieldFlat {...props} />
  return (
    <Suspense fallback={<DotAssemble label="drawing outcomes" height={380} />}>
      <OutcomeField {...props} />
    </Suspense>
  )
}
