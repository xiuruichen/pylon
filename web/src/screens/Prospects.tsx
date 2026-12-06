import { useMemo, useState } from 'react'
import { Card, DotAssemble } from '../components/ui'
import { type Prospect, loadProspects, loadRecord } from '../lib/data'
import { POSITION_COLOR, isPosition } from '../lib/positions'
import { useResource } from '../lib/store'

const pts = (v: number | null) => (v == null ? 'not yet' : `${v.toFixed(0)} pts`)

export function Prospects() {
  const { data: P, err } = useResource(loadProspects)
  const { data: R } = useResource(loadRecord)
  const [pos, setPos] = useState('WR')
  const [cls, setCls] = useState('ALL')
  const [sel, setSel] = useState<Prospect | null>(null)
  const poss = useMemo(() => [...new Set((P ?? []).map((p) => p.pos))].sort(), [P])
  const classes = useMemo(() => [...new Set((P ?? []).map((p) => p.cls))].sort((a, b) => b - a), [P])
  const vis = useMemo(() => (P ?? []).filter((p) => p.pos === pos && (cls === 'ALL' || String(p.cls) === cls)), [P, pos, cls])
  if (err) return <Card className="p-6 text-sm">Could not load prospects: {err}</Card>
  if (!P) return <Card className="p-4"><DotAssemble label="loading prospects" height={320} /></Card>

  const cur = sel && sel.pos === pos ? sel : (vis.filter((p) => p.cls === 2025).sort((a, b) => a.pick - b.pick)[0] ?? vis[0] ?? null)
  const W = 1000
  const H = 560
  const pad = 30
  const xs = vis.map((p) => p.x)
  const ys = vis.map((p) => p.y)
  const x0 = Math.min(...xs)
  const x1 = Math.max(...xs)
  const y0 = Math.min(...ys)
  const y1 = Math.max(...ys)
  const X = (v: number) => pad + ((v - x0) / (x1 - x0 || 1)) * (W - 2 * pad)
  const Y = (v: number) => pad + ((y1 - v) / (y1 - y0 || 1)) * (H - 2 * pad)
  const color = isPosition(pos) ? POSITION_COLOR[pos] : '#888'
  const compSet = new Set((cur?.comps ?? []).map((k) => `${k.name}|${k.cls}`))
  const comps = (cur?.comps ?? []).map((k) => vis.find((p) => p.name === k.name && p.cls === k.cls)).filter((p): p is Prospect => !!p)

  return (
    <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_380px]">
      <Card className="p-5 lg:p-6">
        <div className="flex flex-wrap items-center gap-2">
          {poss.map((p) => (
            <button key={p} onClick={() => setPos(p)} aria-pressed={pos === p} className="pill mono px-3 py-1 text-[11px]" style={{ background: pos === p ? (isPosition(p) ? POSITION_COLOR[p] : '#888') : undefined, color: pos === p ? '#0d0d0e' : 'var(--pylon-text-mid)' }}>{p}</button>
          ))}
          <select value={cls} onChange={(e) => setCls(e.target.value)} className="pill mono ml-2 px-3 py-1 text-[11px]" aria-label="Draft class" style={{ color: 'var(--pylon-text)' }}>
            <option value="ALL">all classes</option>
            {classes.map((c) => (<option key={c} value={c}>{c}</option>))}
          </select>
          <span className="mono ml-auto text-[10px]" style={{ color: 'var(--pylon-text-dim)' }}>{vis.length} prospects</span>
        </div>
        <svg viewBox={`0 0 ${W} ${H}`} className="mt-3 w-full" role="img" aria-label="Prospect similarity map">
          {comps.map((m) => cur && (<line key={m.name + m.cls} x1={X(cur.x)} y1={Y(cur.y)} x2={X(m.x)} y2={Y(m.y)} stroke="#ffc857" opacity={0.45} />))}
          {vis.map((p) => {
            const r = 3 + 6 * (1 - Math.log(p.pick) / Math.log(260))
            const hot = p === cur || compSet.has(`${p.name}|${p.cls}`)
            return (
              <circle key={p.name + p.cls} cx={X(p.x)} cy={Y(p.y)} r={r} fill={color} opacity={hot ? 1 : 0.5} className="cursor-pointer" onClick={() => setSel(p)} onPointerEnter={(e) => { if (e.pointerType === 'mouse') setSel(p) }}>
                <title>{p.name} · {p.cls} · pick #{p.pick}</title>
              </circle>
            )
          })}
          {cur && <circle cx={X(cur.x)} cy={Y(cur.y)} r={13} fill="none" stroke="#ffc857" strokeWidth="2" />}
        </svg>
        <p className="mono mt-2 text-[10px]" style={{ color: 'var(--pylon-text-dim)' }}>Axes are the first two principal components of this position's draft-time features, so only players of one position are comparable. Larger dot = earlier pick.</p>
      </Card>

      <div className="flex flex-col gap-4">
        {cur && (
          <Card className="p-5 lg:p-6">
            <h2 className="text-2xl font-light">{cur.name}</h2>
            <div className="mono mt-1 text-[11px]" style={{ color: 'var(--pylon-text-mid)' }}>{cur.pos} · class {cur.cls} · pick #{cur.pick}</div>
            <div className="mt-4 grid grid-cols-2 gap-4">
              <div><div className="label">rookie year</div><div className="big mt-1 text-3xl">{pts(cur.y1)}</div></div>
              <div><div className="label">second year</div><div className="big mt-1 text-3xl">{pts(cur.y2)}</div></div>
            </div>
            <div className="mono mt-1 text-[10px]" style={{ color: 'var(--pylon-text-dim)' }}>16-game PPR</div>
            <div className="label mt-5">closest earlier prospects</div>
            <div className="mt-2 flex flex-col gap-1">
              {(cur.comps ?? []).map((k) => (
                <div key={k.name + k.cls} className="flex items-center gap-3 rounded-2xl px-3 py-2" style={{ background: 'var(--pylon-surface)' }}>
                  <b className="text-sm font-normal">{k.name}</b>
                  <span className="mono ml-auto text-[10px]" style={{ color: 'var(--pylon-text-mid)' }}>{k.cls} · #{k.pick} · {k.y1 == null ? '–' : k.y1.toFixed(0)} / {k.y2 == null ? '–' : k.y2.toFixed(0)}</span>
                </div>
              ))}
              {!(cur.comps ?? []).length && <div className="mono text-[11px]" style={{ color: 'var(--pylon-text-dim)' }}>no earlier classes</div>}
            </div>
            <p className="mono mt-3 text-[10px]" style={{ color: 'var(--pylon-text-dim)' }}>Columns: rookie-year / second-year points. Similarity uses draft slot, age, size and athletic testing (position-specific).</p>
          </Card>
        )}
        {R && (
          <Card className="p-5 lg:p-6">
            <div className="label">backtest finding</div>
            <p className="mt-2 text-sm leading-relaxed" style={{ color: 'var(--pylon-text-mid)' }}>
              Combine athletic testing does not improve rookie-year predictions beyond draft slot: RMSE {R.prospects.m1.toFixed(1)} with draft capital alone, {R.prospects.m3.toFixed(1)} with capital plus testing; difference {R.prospects.delta.map((v) => v.toFixed(2)).join(' · ')} (point · 95% interval). Draft capital explains about 38% of the variance across 18 draft classes, walk-forward (docs/results/prospects.md).
            </p>
          </Card>
        )}
      </div>
    </div>
  )
}
