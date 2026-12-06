import { Suspense, lazy, useEffect, useMemo, useRef, useState } from 'react'
import { Card, DotAssemble, ModelNote } from '../components/ui'
import { haptic, useCapability } from '../lib/capability'
import { type Decisions, loadDecisions, loadDrives } from '../lib/data'
import { ACTIONS, ACTION_COLOR, bestAction, bestValue, fieldLabel } from '../lib/decide'
import { sampleDrive } from '../lib/drive'
import { useSpring } from '../lib/spring'
import { useResource } from '../lib/store'

const ValueSurface = lazy(() => import('../three/ValueSurface').then((m) => ({ default: m.ValueSurface })))

/** Flat twin of the value surface: one cell per situation, coloured by the best choice, brighter for higher value. */
function HeatGrid({ T, ytg, yl, onPick }: { T: Decisions; ytg: number; yl: number; onPick: (ytg: number, yl: number) => void }) {
  const W = 990
  const H = 200
  const cw = W / 99
  const ch = H / 20
  const cells = []
  for (let a = 0; a < 20; a++)
    for (let b = 0; b < 99; b++) {
      const q = T.q[a][b]
      const v = bestValue(q)
      cells.push(<rect key={`${a}-${b}`} x={(99 - T.yl[b]) * cw} y={a * ch} width={cw + 0.4} height={ch + 0.4} fill={ACTION_COLOR[bestAction(q)]} opacity={0.18 + 0.7 * Math.max(0, Math.min(1, (v + 2) / 6))} />)
    }
  return (
    <svg viewBox={`0 0 ${W} ${H + 18}`} className="w-full cursor-crosshair touch-none rounded-2xl" role="img" aria-label="Best fourth-down choice by distance and field position"
      onPointerDown={(e) => {
        const b = e.currentTarget.getBoundingClientRect()
        const x = ((e.clientX - b.left) / b.width) * W
        const y = ((e.clientY - b.top) / b.height) * (H + 18)
        onPick(Math.max(1, Math.min(20, Math.floor(y / ch) + 1)), Math.max(1, Math.min(99, 99 - Math.floor(x / cw))))
      }}>
      {cells}
      <rect x={(99 - yl) * cw - 3} y={(ytg - 1) * ch - 3} width={cw + 6} height={ch + 6} rx={4} fill="none" stroke="#fff" strokeWidth="2" />
      <text x={6} y={14} fontSize="12" fill="rgb(255 255 255 / 0.7)" fontFamily="ui-monospace, monospace">1 yard to go</text>
      <text x={6} y={H - 6} fontSize="12" fill="rgb(255 255 255 / 0.7)" fontFamily="ui-monospace, monospace">20 yards to go</text>
      <text x={0} y={H + 14} fontSize="12" fill="rgb(232 230 225 / 0.4)" fontFamily="ui-monospace, monospace">own goal line</text>
      <text x={W} y={H + 14} fontSize="12" fill="rgb(232 230 225 / 0.4)" textAnchor="end" fontFamily="ui-monospace, monospace">opponent end zone →</text>
    </svg>
  )
}

function Bars({ q, best }: { q: (number | null)[]; best: number }) {
  const vals = q.filter((v): v is number => v != null)
  const lo = Math.min(...vals, 0) - 0.2
  const hi = Math.max(...vals, 0) + 0.2
  return (
    <div className="flex flex-col gap-2.5">
      {q.map((v, i) => {
        const ok = v != null
        const on = ok ? Math.max(1, Math.round(((v - lo) / (hi - lo)) * 18)) : 0
        return (
          <div key={i} className="grid grid-cols-[80px_minmax(0,1fr)_44px] items-center gap-3" style={{ opacity: ok ? 1 : 0.4 }}>
            <span className="mono text-[11px]" style={{ color: i === best ? ACTION_COLOR[i] : 'var(--pylon-text-mid)' }}>{ACTIONS[i]}</span>
            <span className="flex min-w-0 gap-[2px]" aria-hidden>
              {Array.from({ length: 18 }, (_, k) => (<i key={k} className="block aspect-square min-w-0 max-w-[8px] flex-1 rounded-full transition-colors duration-200" style={{ background: k < on ? ACTION_COLOR[i] : 'rgb(255 255 255 / 0.07)', opacity: k < on && i !== best ? 0.55 : 1 }} />))}
            </span>
            <b className="mono text-right text-xs font-medium">{ok ? v.toFixed(2) : 'n/a'}</b>
          </div>
        )
      })}
    </div>
  )
}

function DriveReplay() {
  const { data: D } = useResource(loadDrives)
  const key = D ? Object.keys(D).at(-1)! : null
  const offenses = D && key ? D[key].offenses : null
  const [team, setTeam] = useState<string | null>(null)
  const [seed, setSeed] = useState(1)
  const [step, setStep] = useState(0)
  const t = team ?? (offenses ? Object.keys(offenses).sort()[0] : null)
  const drive = useMemo(() => (offenses && t ? sampleDrive(offenses[t], seed) : null), [offenses, t, seed])
  const timer = useRef<number | undefined>(undefined)
  useEffect(() => {
    if (!drive) return
    setStep(0)
    window.clearInterval(timer.current)
    const reduced = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches
    if (reduced) {
      setStep(drive.path.length - 1)
      return
    }
    let s = 0
    timer.current = window.setInterval(() => {
      s += 1
      setStep(s)
      if (s >= drive.path.length - 1) window.clearInterval(timer.current)
    }, 520)
    return () => window.clearInterval(timer.current)
  }, [drive])
  const ball = useSpring(drive ? drive.path[Math.min(step, drive.path.length - 1)] : 75, 90, 14)
  if (!D || !offenses || !drive || !t) return <DotAssemble label="loading drives" height={160} />
  const o = offenses[t]
  const done = step >= drive.path.length - 1
  const W = 1000
  const xOf = (yl: number) => 24 + ((100 - yl) / 100) * (W - 48)
  return (
    <div>
      <div className="flex flex-wrap items-center gap-2">
        <select value={t} onChange={(e) => setTeam(e.target.value)} className="pill mono px-3 py-1.5 text-xs" aria-label="Offense" style={{ color: 'var(--pylon-text)' }}>
          {Object.keys(offenses).sort().map((k) => (<option key={k} value={k}>{k} vs {offenses[k].opp}</option>))}
        </select>
        <button className="pill mono px-4 py-1.5 text-xs" onClick={() => { haptic(); setSeed((s) => s + 1) }}>simulate a drive</button>
        <span className="mono text-[11px]" style={{ color: 'var(--pylon-text-mid)' }} aria-live="polite">{done ? `${drive.outcome}${drive.points ? ` · ${drive.points} pts` : ''}` : `play ${step} of ${drive.path.length - 1}`}</span>
      </div>
      <svg viewBox={`0 0 ${W} 110`} className="mt-3 w-full" role="img" aria-label="Simulated drive">
        {Array.from({ length: 21 }, (_, k) => k * 5).map((y) => (
          <g key={y}>
            <line x1={xOf(100 - y)} x2={xOf(100 - y)} y1={20} y2={80} stroke="#fff" opacity={y % 10 === 0 ? 0.14 : 0.06} />
            {y % 10 === 0 && y > 0 && y < 100 && <text x={xOf(100 - y)} y={98} fontSize="12" textAnchor="middle" fill="rgb(232 230 225 / 0.35)" fontFamily="ui-monospace, monospace">{y <= 50 ? y : 100 - y}</text>}
          </g>
        ))}
        {drive.path.slice(0, Math.min(step, drive.path.length - 1) + 1).map((y, i) => (
          <circle key={i} cx={xOf(y)} cy={50} r={3} fill="#2ee6c2" opacity={0.35} />
        ))}
        <circle cx={xOf(ball)} cy={50} r={11} fill="#f4f1ea" />
        <circle cx={xOf(ball)} cy={50} r={11} fill="none" stroke="#2ee6c2" strokeWidth="2" opacity={0.7} />
      </svg>
      <div className="mt-3 grid grid-cols-3 gap-4 sm:grid-cols-6">
        {Object.entries(o.outcomes).map(([k, p]) => (
          <div key={k}><div className="label">{k}</div><div className="big text-xl" style={{ color: done && drive.outcome === k ? '#2ee6c2' : undefined }}>{Math.round(p * 100)}%</div></div>
        ))}
      </div>
      <p className="mono mt-3 text-[10px]" style={{ color: 'var(--pylon-text-dim)' }}>
        The outcome is drawn from this offense's simulated outcome rates ({o.pts_per_drive.toFixed(2)} points a drive, {o.plays_per_drive.toFixed(1)} plays). The path between the 25 and the finish is illustrative, not a simulated play sequence. The drive model has no clock, penalties or defensive scoring.
      </p>
    </div>
  )
}

export function Decide() {
  const { data: T, err } = useResource(loadDecisions)
  const cap = useCapability()
  const [ytg, setYtg] = useState(4)
  const [yl, setYl] = useState(45)
  const ytgS = useSpring(ytg, 200, 22)
  if (err) return <Card className="p-6 text-sm">Could not load decisions: {err}</Card>
  if (!T) return <Card className="p-4"><DotAssemble label="loading value table" height={320} /></Card>
  const q = T.q[ytg - 1][yl - 1]
  const best = bestAction(q)
  const bv = q[best] ?? 0
  const gap = q[0] != null ? bv - q[0] : null
  return (
    <div className="grid gap-4 xl:grid-cols-[380px_minmax(0,1fr)]">
      <Card className="flex flex-col gap-5 p-5 lg:p-6">
        <div><div className="label">fourth down</div><div className="mt-1 text-xl font-light">Go, kick or punt?</div></div>
        <label className="flex flex-col gap-2">
          <span className="flex items-baseline justify-between"><span className="label">yards to go</span><b className="big text-2xl">{Math.round(ytgS)}</b></span>
          <input type="range" min={1} max={20} value={ytg} onChange={(e) => setYtg(Number(e.target.value))} aria-label="Yards to go" />
        </label>
        <label className="flex flex-col gap-2">
          <span className="flex items-baseline justify-between"><span className="label">field position</span><b className="big text-2xl">{fieldLabel(yl)}</b></span>
          <input type="range" min={1} max={99} value={yl} onChange={(e) => setYl(Number(e.target.value))} aria-label="Yards to the end zone" />
        </label>
        <div className="card-inset p-4" aria-live="polite">
          <div className="label">model picks</div>
          <div className="big mt-1 text-3xl" style={{ color: ACTION_COLOR[best] }}>{ACTIONS[best]}</div>
          <div className="mono mt-1 text-[11px]" style={{ color: 'var(--pylon-text-mid)' }}>{best === 0 || gap == null ? `${bv.toFixed(2)} expected net points` : `going for it is ${gap.toFixed(2)} points worse`}</div>
        </div>
        <Bars q={q} best={best} />
        <p className="mono text-[10px]" style={{ color: 'var(--pylon-text-dim)' }}>
          Expected net points of the possession, counting the field position the opponent receives. Exact dynamic programming on the drive model fitted through {T.fitted_through}. It ignores score, clock, weather, personnel and who is on the field, and its go region at 3 to 4 yards is almost certainly too wide (conversion odds are pooled over all downs). <ModelNote />
        </p>
      </Card>

      <div className="flex min-w-0 flex-col gap-4">
        <Card className="p-5 lg:p-6">
          <div className="flex items-baseline gap-3">
            <span className="label">value surface</span>
            <span className="mono text-[10px]" style={{ color: 'var(--pylon-text-dim)' }}>height = best choice's expected points · colour = which choice · {cap.rich ? 'drag to rotate' : 'tap a cell'}</span>
          </div>
          <div className="mt-2 h-[300px] sm:h-[380px]">
            {cap.rich ? (
              <Suspense fallback={<DotAssemble label="building surface" height={380} />}><ValueSurface T={T} ytg={ytg} yl={yl} /></Suspense>
            ) : (
              <div className="flex h-full items-center"><HeatGrid T={T} ytg={ytg} yl={yl} onPick={(a, b) => { haptic(6); setYtg(a); setYl(b) }} /></div>
            )}
          </div>
          <div className="mono mt-2 flex gap-4 text-[10px]">
            {ACTIONS.map((a, i) => (<span key={a} className="flex items-center gap-1.5" style={{ color: 'var(--pylon-text-mid)' }}><i className="block h-2 w-2 rounded-full" style={{ background: ACTION_COLOR[i] }} />{a}</span>))}
          </div>
        </Card>
        <Card className="p-5 lg:p-6">
          <div className="label mb-3">simulated drive</div>
          <DriveReplay />
        </Card>
      </div>
    </div>
  )
}
