import { useMemo, useState } from 'react'
import { useNavigate, useSearchParams } from 'react-router-dom'
import { accentOf, bandOf, distOf } from '../components/Field'
import { Card, DotAssemble, ModelNote } from '../components/ui'
import { haptic } from '../lib/capability'
import { type Player, uid } from '../lib/data'
import { GRID, pBeats, pmf, probAtLeast } from '../lib/dist'
import { useForecast } from '../lib/store'

const pct = (x: number) => `${Math.round(x * 100)}%`
const MAX = 3

/** Plain-language start/sit line from the stored numbers only: expected points, P(active), P(A beats B), and whether the 50% ranges overlap. */
export function verdict(a: Player, b: Player): string {
  const pa = pBeats(distOf(a), distOf(b))
  const better = pa >= 0.5 ? a : b
  const worse = better === a ? b : a
  const pw = better === a ? pa : 1 - pa
  const bb = bandOf(better)
  const bw = bandOf(worse)
  const overlap = bb.lo50 <= bw.hi50 && bw.lo50 <= bb.hi50
  const risk = better.p_active < 0.85 ? ` ${better.name.split(' ').slice(-1)[0]} carries risk: ${pct(better.p_active)} chance to play.` : ''
  return `The model favours ${better.name}, who scores more than ${worse.name} in ${pct(pw)} of simulated games${pw < 0.6 ? ', which is close to a coin flip' : ''}. Expected ${better.expected.toFixed(1)} against ${worse.expected.toFixed(1)}.${overlap ? ' Their usual ranges (50%) overlap.' : ''}${risk}`
}

export function Compare() {
  const { fc } = useForecast()
  const nav = useNavigate()
  const [sp, setSp] = useSearchParams()
  const [t, setT] = useState(0)
  const [q, setQ] = useState('')
  const ids = sp.getAll('p').slice(0, MAX)
  const players = useMemo(() => ids.map((i) => fc?.players.find((p) => uid(p) === i)).filter((p): p is Player => !!p), [fc, ids.join('|')])
  const choices = useMemo(() => {
    if (!fc) return []
    const s = q.trim().toLowerCase()
    return [...fc.players]
      .sort((a, b) => b.expected - a.expected)
      .filter((p) => !ids.includes(uid(p)) && (!s || p.name.toLowerCase().includes(s) || p.team.toLowerCase() === s))
      .slice(0, 8)
  }, [fc, q, ids.join('|')])
  if (!fc) return <Card className="p-4"><DotAssemble height={320} /></Card>

  const set = (next: string[]) => setSp({ p: next }, { replace: true })
  const n = Math.ceil(Math.max(1, ...players.map((p) => p.hist_max)) / GRID) + 2
  const curves = players.map((p) => ({ p, m: pmf(distOf(p), n) }))
  const peak = Math.max(1e-9, ...curves.flatMap((c) => c.m.slice(1)))
  const W = 1000
  const H = 300
  const xs = (i: number) => 20 + (i / (n - 1)) * (W - 40)
  const path = (m: number[]) => `M${xs(1)},${H - 30} ` + m.slice(1).map((v, i) => `L${xs(i + 1)},${H - 30 - (v / peak) * (H - 60)}`).join(' ') + ` L${xs(n - 1)},${H - 30} Z`
  const maxPts = n * GRID
  const tx = xs(t / GRID)
  const full = players.length >= MAX

  return (
    <div className="grid gap-4 lg:grid-cols-[320px_minmax(0,1fr)]">
      <Card className="flex flex-col gap-3 p-4">
        <div className="label">compare up to three</div>
        {players.map((p) => (
          <div key={uid(p)} className="card-inset flex items-center gap-3 px-4 py-3">
            <span className="h-2.5 w-2.5 rounded-full" style={{ background: accentOf(p) }} />
            <button className="min-w-0 flex-1 truncate text-left text-sm" onClick={() => nav(`/player/${encodeURIComponent(uid(p))}`)}>{p.name}</button>
            <span className="mono text-[10px]" style={{ color: 'var(--pylon-text-dim)' }}>{p.pos} {p.team}</span>
            <button className="pill mono px-2 py-0.5 text-[11px]" onClick={() => { haptic(); set(ids.filter((x) => x !== uid(p))) }} aria-label={`Remove ${p.name}`}>×</button>
          </div>
        ))}
        {!full && (
          <>
            <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="add a player" className="card-inset mono px-4 py-2 text-xs outline-none" aria-label="Add a player" />
            <div className="flex flex-col gap-1">
              {choices.map((p) => (
                <button key={uid(p)} onClick={() => { haptic(); set([...ids, uid(p)]); setQ('') }} className="press flex items-center gap-2 rounded-2xl px-3 py-2 text-left hover:bg-[var(--pylon-raised)]">
                  <span className="h-2 w-2 rounded-full" style={{ background: accentOf(p) }} />
                  <span className="truncate text-sm">{p.name}</span>
                  <span className="mono ml-auto text-[10px]" style={{ color: 'var(--pylon-text-dim)' }}>{p.expected.toFixed(1)}</span>
                </button>
              ))}
            </div>
          </>
        )}
      </Card>

      <section className="flex min-w-0 flex-col gap-4">
        <Card className="p-5 lg:p-6">
          {players.length < 2 ? (
            <div className="mono text-sm" style={{ color: 'var(--pylon-text-mid)' }}>Pick two or three players to overlay their outcomes.</div>
          ) : (
            <>
              <div className="text-lg font-light leading-snug" aria-live="polite">{verdict(players[0], players[1])}</div>
              <div className="mono mt-1 text-[10px]" style={{ color: 'var(--pylon-text-dim)' }}>Players are treated as independent; same-game correlation is not modelled. <ModelNote /></div>
              <svg viewBox={`0 0 ${W} ${H}`} className="mt-4 w-full" role="img" aria-label="Overlaid outcome distributions">
                {curves.map(({ p, m }) => (
                  <g key={uid(p)}>
                    <path d={path(m)} fill={accentOf(p)} opacity={0.16} />
                    <path d={path(m)} fill="none" stroke={accentOf(p)} strokeWidth="2" strokeLinejoin="round" />
                    <circle cx={xs(0)} cy={H - 30 - (m[0] / Math.max(m[0], peak)) * (H - 60) * 0.9} r={5} fill={accentOf(p)} opacity={0.7}>
                      <title>{p.name}: does not play {pct(1 - p.p_active)}</title>
                    </circle>
                  </g>
                ))}
                {Array.from({ length: Math.floor(maxPts / 10) + 1 }, (_, k) => k * 10).map((v) => (
                  <text key={v} x={xs(v / GRID)} y={H - 8} fontSize="13" fill="rgb(232 230 225 / 0.4)" textAnchor="middle" fontFamily="ui-monospace, monospace">{v}</text>
                ))}
                {t > 0 && <line x1={tx} x2={tx} y1={10} y2={H - 30} stroke="#f4f1ea" strokeWidth="1.5" />}
              </svg>
              <label className="mono mt-2 flex items-center gap-3 text-[11px]" style={{ color: 'var(--pylon-text-mid)' }}>
                threshold
                <input type="range" min={0} max={Math.floor(maxPts)} step={0.5} value={t} onChange={(e) => setT(Number(e.target.value))} className="flex-1" aria-label="Points threshold" />
                <span className="big w-14 text-right text-lg">{t.toFixed(1)}</span>
              </label>
            </>
          )}
        </Card>

        {players.length >= 2 && (
          <Card className="grid gap-5 p-5 sm:grid-cols-3 lg:p-6">
            {players.map((p) => (
              <div key={uid(p)}>
                <div className="flex items-center gap-2"><span className="h-2 w-2 rounded-full" style={{ background: accentOf(p) }} /><span className="truncate text-sm">{p.name}</span></div>
                <div className="big mt-2 text-3xl" style={{ color: accentOf(p) }}>{t > 0 ? pct(probAtLeast(distOf(p), t)) : p.expected.toFixed(1)}</div>
                <div className="mono text-[10px]" style={{ color: 'var(--pylon-text-mid)' }}>{t > 0 ? `chance of ≥ ${t} pts` : 'expected points'}</div>
                <div className="mono mt-1 text-[10px]" style={{ color: 'var(--pylon-text-dim)' }}>P(active) {pct(p.p_active)} · 80% range {bandOf(p).lo80.toFixed(0)}–{bandOf(p).hi80.toFixed(0)}</div>
              </div>
            ))}
            {players.length > 1 && (
              <div className="sm:col-span-3">
                <div className="label">chance of scoring more</div>
                <div className="mt-2 flex flex-wrap gap-2">
                  {players.flatMap((a, i) => players.slice(i + 1).map((b) => (
                    <span key={uid(a) + uid(b)} className="pill mono px-3 py-1.5 text-xs">
                      {a.name.split(' ').slice(-1)[0]} {pct(pBeats(distOf(a), distOf(b)))} · {b.name.split(' ').slice(-1)[0]} {pct(pBeats(distOf(b), distOf(a)))}
                    </span>
                  )))}
                </div>
              </div>
            )}
          </Card>
        )}
      </section>
    </div>
  )
}
