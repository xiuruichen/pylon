import { useMemo, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { accentOf, distOf } from '../components/Field'
import { Card, DotAssemble, ModelNote } from '../components/ui'
import { haptic } from '../lib/capability'
import { type Player, uid } from '../lib/data'
import { GRID, lineupPmf, pmfAtLeast, pmfMean } from '../lib/dist'
import { useForecast } from '../lib/store'

const pct = (x: number) => `${Math.round(x * 100)}%`
const SLOTS: { name: string; ok: string[] }[] = [
  { name: 'QB', ok: ['QB'] },
  { name: 'RB', ok: ['RB'] },
  { name: 'RB', ok: ['RB'] },
  { name: 'WR', ok: ['WR'] },
  { name: 'WR', ok: ['WR'] },
  { name: 'FLEX', ok: ['RB', 'WR', 'TE'] },
]

/** Put ids into the first compatible empty slot (the Forecast screen sends a single id; saved links carry all six slots). */
function normalise(raw: string[], byId: Map<string, Player>): string[] {
  const out = Array<string>(SLOTS.length).fill('')
  if (raw.length === SLOTS.length) {
    raw.forEach((id, i) => { if (id && byId.has(id) && SLOTS[i].ok.includes(byId.get(id)!.pos)) out[i] = id })
    return out
  }
  for (const id of raw) {
    const p = byId.get(id)
    if (!p || out.includes(id)) continue
    const k = SLOTS.findIndex((s, i) => !out[i] && s.ok.includes(p.pos) && s.name !== 'FLEX')
    const j = k >= 0 ? k : SLOTS.findIndex((s, i) => !out[i] && s.ok.includes(p.pos))
    if (j >= 0) out[j] = id
  }
  return out
}

export function Lineup() {
  const { fc } = useForecast()
  const [sp, setSp] = useSearchParams()
  const [open, setOpen] = useState<number | null>(null)
  const [t, setT] = useState(100)
  const byId = useMemo(() => new Map((fc?.players ?? []).map((p) => [uid(p), p])), [fc])
  const slots = useMemo(() => normalise(sp.getAll('s'), byId), [sp, byId])
  if (!fc) return <Card className="p-4"><DotAssemble height={320} /></Card>

  const set = (next: string[]) => setSp({ s: next }, { replace: true })
  const filled = slots.map((id) => byId.get(id)).filter((p): p is Player => !!p)
  const m = filled.length ? lineupPmf(filled.map(distOf)) : null
  const mean = m ? pmfMean(m) : 0
  const hi = m ? m.length * GRID : 0
  const autoFill = () => {
    haptic(12)
    const used = new Set<string>()
    const best = (ok: string[]) => [...fc.players].filter((p) => ok.includes(p.pos) && !used.has(uid(p))).sort((a, b) => b.expected - a.expected)[0]
    set(SLOTS.map((s) => { const p = best(s.ok); if (p) used.add(uid(p)); return p ? uid(p) : '' }))
  }
  const W = 1000
  const H = 240
  const bars = m ? m.map((v, i) => ({ v, x: 20 + (i / (m.length - 1)) * (W - 40) })) : []
  const peak = Math.max(1e-9, ...(m ?? [0]))

  return (
    <div className="grid gap-4 lg:grid-cols-[360px_minmax(0,1fr)]">
      <Card className="flex flex-col gap-2 p-4">
        <div className="flex items-center"><span className="label">lineup</span><button onClick={autoFill} className="pill mono ml-auto px-3 py-1 text-[11px]">fill with best</button></div>
        {SLOTS.map((s, i) => {
          const p = byId.get(slots[i])
          return (
            <div key={i}>
              <button onClick={() => setOpen(open === i ? null : i)} className="card-inset press flex w-full items-center gap-3 px-4 py-3 text-left" aria-expanded={open === i}>
                <span className="mono w-9 text-[10px]" style={{ color: 'var(--pylon-text-dim)' }}>{s.name}</span>
                {p ? (<><span className="h-2 w-2 rounded-full" style={{ background: accentOf(p) }} /><span className="truncate text-sm">{p.name}</span><span className="mono ml-auto text-[11px]">{p.expected.toFixed(1)}</span></>) : <span className="text-sm" style={{ color: 'var(--pylon-text-dim)' }}>empty · tap to choose</span>}
              </button>
              {open === i && (
                <div className="rise mt-1 flex max-h-56 flex-col gap-0.5 overflow-y-auto rounded-2xl p-1" style={{ background: 'var(--pylon-surface)' }}>
                  {p && <button className="mono rounded-xl px-3 py-2 text-left text-[11px]" style={{ color: 'var(--pylon-warn)' }} onClick={() => { const n = [...slots]; n[i] = ''; set(n); setOpen(null) }}>remove</button>}
                  {[...fc.players].filter((x) => s.ok.includes(x.pos) && !slots.includes(uid(x))).sort((a, b) => b.expected - a.expected).slice(0, 25).map((x) => (
                    <button key={uid(x)} className="flex items-center gap-2 rounded-xl px-3 py-2 text-left hover:bg-[var(--pylon-raised)]" onClick={() => { haptic(); const n = [...slots]; n[i] = uid(x); set(n); setOpen(null) }}>
                      <span className="h-2 w-2 rounded-full" style={{ background: accentOf(x) }} /><span className="truncate text-sm">{x.name}</span>
                      <span className="mono ml-auto text-[10px]" style={{ color: 'var(--pylon-text-dim)' }}>{x.pos} {x.team} · {x.expected.toFixed(1)}</span>
                    </button>
                  ))}
                </div>
              )}
            </div>
          )
        })}
      </Card>

      <Card className="p-5 lg:p-6">
        {!m ? (
          <div className="mono text-sm" style={{ color: 'var(--pylon-text-mid)' }}>Fill a slot, or press "fill with best", to see the lineup's score distribution.</div>
        ) : (
          <>
            <div className="grid grid-cols-2 gap-6 sm:grid-cols-3">
              <div><div className="label">expected total</div><div className="big mt-1 text-4xl">{mean.toFixed(1)}</div><div className="mono text-[10px]" style={{ color: 'var(--pylon-text-mid)' }}>{filled.length} of {SLOTS.length} slots</div></div>
              <div><div className="label">chance of ≥ {t}</div><div className="big mt-1 text-4xl">{pct(pmfAtLeast(m, t))}</div><div className="mono text-[10px]" style={{ color: 'var(--pylon-text-mid)' }}>move the slider</div></div>
              <div className="col-span-2 sm:col-span-1"><div className="label">note</div><div className="mono mt-1 text-[10px]" style={{ color: 'var(--pylon-text-mid)' }}>Players are treated as independent, so the spread is a little too narrow when teammates share a game. <ModelNote /></div></div>
            </div>
            <svg viewBox={`0 0 ${W} ${H}`} className="mt-4 w-full" role="img" aria-label="Distribution of the lineup total">
              {bars.map((b, i) => (
                <rect key={i} x={b.x - 3} width={6} y={H - 30 - (b.v / peak) * (H - 50)} height={(b.v / peak) * (H - 50)} rx={2.5} fill="#e8e6e1" opacity={i * GRID >= t ? 0.85 : 0.22} />
              ))}
              {[0, 50, 100, 150, 200].filter((v) => v <= hi).map((v) => (
                <text key={v} x={20 + (v / GRID / (m.length - 1)) * (W - 40)} y={H - 8} fontSize="13" fill="rgb(232 230 225 / 0.4)" textAnchor="middle" fontFamily="ui-monospace, monospace">{v}</text>
              ))}
            </svg>
            <label className="mono mt-2 flex items-center gap-3 text-[11px]" style={{ color: 'var(--pylon-text-mid)' }}>
              target
              <input type="range" min={0} max={Math.floor(hi)} step={1} value={Math.min(t, Math.floor(hi))} onChange={(e) => setT(Number(e.target.value))} className="flex-1" aria-label="Lineup target points" />
              <span className="big w-14 text-right text-lg">{t}</span>
            </label>
          </>
        )}
      </Card>
    </div>
  )
}
