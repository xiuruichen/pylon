import { useMemo, useRef } from 'react'
import { type Dist, columnHeights } from '../lib/dist'

export interface Band { lo50: number; hi50: number; lo80: number; hi80: number; lo90: number; hi90: number }

const W = 1000
const H = 380
const COLS = 25
const ROWS = 36
const PAD_L = 24
const PAD_B = 34
const GAP = 22

/** Flat dot-matrix twin of the Outcome Field: same columns, same band brightness, same threshold. Used on weak devices, for reduced motion, and for the PNG card. */
export function FieldFlat({ dist, accent, band, stack, consensus, threshold, onThreshold }: {
  dist: Dist; accent: string; band: Band; stack: number; consensus: number | null; threshold: number | null; onThreshold?: (t: number | null) => void
}) {
  const ref = useRef<SVGSVGElement>(null)
  const heights = useMemo(() => columnHeights(dist, ROWS), [dist])
  const dx = (W - PAD_L - 12 - GAP) / COLS
  const dy = (H - PAD_B - 10) / ROWS
  const r = Math.min(dx, dy) * 0.4
  const x0 = PAD_L + dx / 2
  const xOf = (c: number) => x0 + c * dx + (c > 0 ? GAP : 0)
  const w = dist.histMax / dist.hist.length
  const valueX = (v: number) => x0 + GAP + (v / w + 0.5) * dx // bin k (1-based) is centred on (k - 0.5) * w and drawn at column k
  const cls = (v: number) => (v >= band.lo50 && v <= band.hi50 ? 1 : v >= band.lo80 && v <= band.hi80 ? 0.66 : v >= band.lo90 && v <= band.hi90 ? 0.42 : 0.22)
  const ticks: number[] = []
  for (let v = 0; v <= dist.histMax; v += dist.histMax > 25 ? 10 : 5) ticks.push(v)
  const move = (e: React.PointerEvent) => {
    if (!onThreshold || !ref.current) return
    const b = ref.current.getBoundingClientRect()
    const x = ((e.clientX - b.left) / b.width) * W
    const t = ((x - x0 - GAP) / dx - 0.5) * w
    onThreshold(Math.max(0, Math.min(dist.histMax, Math.round(t * 2) / 2)))
  }
  const dots: React.ReactNode[] = []
  for (let c = 0; c < COLS; c++) {
    const v = c === 0 ? 0 : (c - 0.5) * w
    const below = threshold != null && (c === 0 ? threshold > 0 : v < threshold - 1e-4)
    const lum = c === 0 ? 0.55 : cls(v)
    for (let k = 0; k < ROWS; k++) {
      const vis = Math.max(0, Math.min(1, heights[c] - k))
      if (vis < 0.05) break
      dots.push(
        <circle key={`${c}-${k}`} cx={xOf(c)} cy={H - PAD_B - (k + 0.5) * dy} r={r * (0.45 + 0.55 * vis)} fill={c === 0 ? '#9fa3ad' : accent} opacity={lum * (below ? 0.2 : 1)} />,
      )
    }
  }
  return (
    <svg ref={ref} viewBox={`0 0 ${W} ${H}`} className="h-full w-full touch-pan-y" onPointerMove={move} onPointerLeave={() => onThreshold?.(null)} role="img"
      aria-label={`Distribution of simulated points. Stack ${stack.toFixed(1)}${consensus != null ? `, consensus ${consensus.toFixed(1)}` : ''}.`}>
      {dots}
      {ticks.map((v) => (
        <text key={v} x={valueX(v)} y={H - 12} fontSize="13" fill="rgb(232 230 225 / 0.4)" textAnchor="middle" fontFamily="ui-monospace, monospace">{v}</text>
      ))}
      <text x={xOf(0)} y={H - 12} fontSize="13" fill="rgb(232 230 225 / 0.4)" textAnchor="middle" fontFamily="ui-monospace, monospace">out</text>
      <line x1={valueX(stack)} x2={valueX(stack)} y1={14} y2={H - PAD_B} stroke="#f4f1ea" strokeDasharray="4 5" />
      <text x={valueX(stack)} y={10} fontSize="13" fill="#f4f1ea" textAnchor="middle" fontFamily="ui-monospace, monospace">stack {stack.toFixed(1)}</text>
      {consensus != null && <line x1={valueX(consensus)} x2={valueX(consensus)} y1={H * 0.25} y2={H - PAD_B} stroke="#ffc857" strokeDasharray="2 6" />}
      {consensus != null && <text x={valueX(consensus)} y={H * 0.25 - 4} fontSize="13" fill="#ffc857" textAnchor="middle" fontFamily="ui-monospace, monospace">consensus {consensus.toFixed(1)}</text>}
      {threshold != null && threshold > 0 && <line x1={valueX(threshold)} x2={valueX(threshold)} y1={14} y2={H - PAD_B} stroke={accent} strokeWidth="2" />}
    </svg>
  )
}
