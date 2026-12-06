import { lazy, Suspense, useEffect, useMemo, useState } from 'react'
import { PlayerList, rankPlayers } from './components/PlayerList'
import { type DataIndex, type Forecast, type Player, gameFor, loadForecast, loadIndex, uid } from './lib/data'
import { probAtLeast } from './lib/dist'
import { POSITIONS, POSITION_COLOR, isPosition } from './lib/positions'

const OutcomeField = lazy(() => import('./three/OutcomeField').then((m) => ({ default: m.OutcomeField })))

const pct = (x: number) => `${Math.round(x * 100)}%`

function Stat({ label, value, sub }: { label: string; value: string; sub?: string }) {
  return (
    <div className="min-w-0">
      <div className="mono text-[10px] uppercase tracking-wider" style={{ color: 'var(--pylon-text-dim)' }}>{label}</div>
      <div className="mt-1 text-3xl font-light tabular-nums tracking-tight">{value}</div>
      {sub && <div className="mono mt-0.5 text-[10px]" style={{ color: 'var(--pylon-text-mid)' }}>{sub}</div>}
    </div>
  )
}

export default function App() {
  const [index, setIndex] = useState<DataIndex | null>(null)
  const [file, setFile] = useState<string | null>(null)
  const [fc, setFc] = useState<Forecast | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [pos, setPos] = useState('ALL')
  const [query, setQuery] = useState('')
  const [selected, setSelected] = useState<string | null>(null)
  const [preview, setPreview] = useState<string | null>(null)
  const [threshold, setThreshold] = useState<number | null>(null)
  const [theme, setTheme] = useState<'dark' | 'light'>('dark')

  useEffect(() => {
    loadIndex()
      .then((ix) => {
        setIndex(ix)
        const live = ix.forecasts.filter((f) => !f.replay)
        setFile((live.at(-1) ?? ix.forecasts.at(-1))?.file ?? null)
      })
      .catch((e) => setErr(String(e)))
  }, [])
  useEffect(() => {
    if (!file) return
    loadForecast(file)
      .then((f) => {
        setFc(f)
        const first = rankPlayers(f.players, 'ALL', '')[0]
        setSelected(first ? uid(first) : null)
      })
      .catch((e) => setErr(String(e)))
  }, [file])

  const visible = useMemo(() => (fc ? rankPlayers(fc.players, pos, query) : []), [fc, pos, query])
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (!visible.length || (e.target as HTMLElement).tagName === 'INPUT') return
      if (e.key !== 'ArrowDown' && e.key !== 'ArrowUp') return
      e.preventDefault()
      const i = Math.max(0, visible.findIndex((p) => uid(p) === selected))
      setSelected(uid(visible[Math.max(0, Math.min(visible.length - 1, i + (e.key === 'ArrowDown' ? 1 : -1)))]))
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [visible, selected])

  const shown: Player | undefined = fc?.players.find((p) => uid(p) === (preview ?? selected))
  const dist = useMemo(() => (shown ? { hist: shown.hist, histMax: shown.hist_max, pActive: shown.p_active } : null), [shown])
  const present = POSITIONS.filter((p) => fc?.players.some((x) => x.pos === p))
  const accent = shown && isPosition(shown.pos) ? POSITION_COLOR[shown.pos] : '#888'
  const g = fc && shown ? gameFor(fc, shown.team) : null
  const b = shown?.band ?? {}
  const band = {
    lo50: b.lo50 ?? 0, hi50: b.hi50 ?? 0, lo80: b.lo80 ?? 0, hi80: b.hi80 ?? 0, lo90: b.lo90 ?? 0, hi90: b.hi90 ?? shown?.hist_max ?? 0,
  }
  const pAt = dist && threshold != null && threshold > 0 ? probAtLeast(dist, threshold) : null

  if (err) return <div className="mono p-10 text-sm">Could not load data: {err}. Run <code>uv run nflml export-web</code>.</div>
  if (!fc || !shown || !dist) return <div className="mono p-10 text-xs" style={{ color: 'var(--pylon-text-dim)' }}>loading</div>

  return (
    <div data-theme={theme} className="flex min-h-full flex-col" style={{ background: 'var(--pylon-page)', color: 'var(--pylon-text)' }}>
      <header className="flex flex-wrap items-center gap-4 px-6 py-4">
        <div className="mono text-sm tracking-[0.3em]">PYLON</div>
        <select
          value={file ?? ''}
          onChange={(e) => setFile(e.target.value)}
          className="mono rounded-full px-3 py-1.5 text-xs"
          style={{ background: 'var(--pylon-raised)', color: 'var(--pylon-text)', boxShadow: 'var(--pylon-edge)' }}
          aria-label="Forecast"
        >
          {index?.forecasts.map((f) => (
            <option key={f.file} value={f.file}>
              {f.season} week {f.week} · {f.model_version}{f.replay ? ' · replay' : ' · live'}
            </option>
          ))}
        </select>
        <div className="ml-auto flex items-center gap-2">
          {['ALL', ...present].map((p) => (
            <button
              key={p}
              onClick={() => setPos(p)}
              className="mono rounded-full px-3 py-1.5 text-xs transition-transform active:scale-95"
              style={{
                background: pos === p ? (p === 'ALL' ? 'var(--pylon-text)' : POSITION_COLOR[p as keyof typeof POSITION_COLOR]) : 'var(--pylon-raised)',
                color: pos === p ? '#0d0d0e' : 'var(--pylon-text-mid)',
                boxShadow: 'var(--pylon-edge)',
              }}
            >
              {p}
            </button>
          ))}
          <button
            onClick={() => setTheme(theme === 'dark' ? 'light' : 'dark')}
            className="mono rounded-full px-3 py-1.5 text-xs"
            style={{ background: 'var(--pylon-raised)', boxShadow: 'var(--pylon-edge)' }}
            aria-label="Toggle theme"
          >
            {theme}
          </button>
        </div>
      </header>

      <main className="grid flex-1 gap-4 px-6 pb-6 lg:grid-cols-[340px_1fr]" style={{ minHeight: 0 }}>
        <aside
          className="flex max-h-[78vh] flex-col gap-3 rounded-[28px] p-3"
          style={{ background: 'var(--pylon-panel)', boxShadow: 'var(--pylon-edge)' }}
        >
          <input
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="search player or team"
            className="mono rounded-full px-4 py-2 text-xs outline-none"
            style={{ background: 'var(--pylon-surface)', color: 'var(--pylon-text)', boxShadow: 'var(--pylon-edge)' }}
          />
          <div className="mono flex justify-between px-3 text-[10px]" style={{ color: 'var(--pylon-text-dim)' }}>
            <span>expected points = stack x P(active)</span>
            <span>↑↓ to browse</span>
          </div>
          <PlayerList players={fc.players} selectedId={selected} onSelect={(id) => { setSelected(id); setThreshold(null) }} onPreview={setPreview} pos={pos} query={query} />
        </aside>

        <section className="flex flex-col gap-4">
          <div className="rounded-[28px] p-6" style={{ background: 'var(--pylon-panel)', boxShadow: 'var(--pylon-edge)' }}>
            <div className="flex flex-wrap items-baseline gap-x-4 gap-y-1">
              <h1 className="text-3xl font-light tracking-tight">{shown.name}</h1>
              <span className="mono rounded-full px-2.5 py-0.5 text-[11px]" style={{ background: accent, color: '#0d0d0e' }}>{shown.pos}</span>
              {shown.status && <span className="mono text-xs" style={{ color: '#ff9a6b' }}>{shown.status}</span>}
              {preview && preview !== selected && <span className="mono text-[10px]" style={{ color: 'var(--pylon-text-dim)' }}>preview</span>}
            </div>
            <div className="mono mt-1 text-[11px]" style={{ color: 'var(--pylon-text-mid)' }}>{g?.text ?? `${shown.team} vs ${shown.opp ?? '?'}`}</div>

            <div className="relative mt-2 h-[430px]">
              <Suspense fallback={<div className="mono p-6 text-xs" style={{ color: 'var(--pylon-text-dim)' }}>drawing outcomes</div>}>
                <OutcomeField
                  dist={dist}
                  accent={accent}
                  band={band}
                  stack={shown.stack}
                  consensus={shown.ecr_pts}
                  threshold={threshold}
                  onThreshold={setThreshold}
                />
              </Suspense>
              <div className="mono pointer-events-none absolute right-2 top-2 text-right text-[11px]" style={{ color: 'var(--pylon-text-mid)' }}>
                {pAt != null ? (
                  <>
                    <div className="text-2xl font-light tabular-nums" style={{ color: accent }}>{pct(pAt)}</div>
                    <div>chance of ≥ {threshold} pts</div>
                  </>
                ) : (
                  <div style={{ color: 'var(--pylon-text-dim)' }}>move across the field<br />for a chance of ≥ X pts</div>
                )}
              </div>
              <div className="mono pointer-events-none absolute bottom-1 left-2 text-[10px]" style={{ color: 'var(--pylon-text-dim)' }}>
                brightest dots = 50% band · then 80% · 90% · left column = does not play ({pct(1 - shown.p_active)})
              </div>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-6 rounded-[28px] p-6 sm:grid-cols-3 lg:grid-cols-6" style={{ background: 'var(--pylon-panel)', boxShadow: 'var(--pylon-edge)' }}>
            <Stat label="expected" value={shown.expected.toFixed(1)} sub="stack x P(active)" />
            <Stat label="if he plays" value={shown.stack.toFixed(1)} sub={`sim ${shown.sim_if_plays.toFixed(1)}`} />
            <Stat label="P(active)" value={pct(shown.p_active)} sub={shown.status ?? 'no report flag'} />
            <Stat label="consensus" value={shown.ecr_pts != null ? shown.ecr_pts.toFixed(1) : '–'} sub={shown.ecr_rank != null ? `rank ${shown.ecr_rank.toFixed(0)}` : 'unranked'} />
            <Stat label="50% range" value={`${band.lo50.toFixed(0)}–${band.hi50.toFixed(0)}`} sub="when active" />
            <Stat label="90% range" value={`${band.lo90.toFixed(0)}–${band.hi90.toFixed(0)}`} sub="when active" />
          </div>
        </section>
      </main>
    </div>
  )
}
