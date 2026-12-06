import { useEffect, useMemo, useState } from 'react'
import { useNavigate, useParams } from 'react-router-dom'
import { Field, accentOf, bandOf, distOf } from '../components/Field'
import { PlayerList, rankPlayers } from '../components/PlayerList'
import { Card, DotAssemble, ModelNote, Stat } from '../components/ui'
import { haptic } from '../lib/capability'
import { downloadCanvas, playerCard } from '../lib/card'
import { gameFor, uid } from '../lib/data'
import { probAtLeast } from '../lib/dist'
import { POSITIONS, POSITION_COLOR } from '../lib/positions'
import { useForecast } from '../lib/store'

const pct = (x: number) => `${Math.round(x * 100)}%`

export function Forecast() {
  const { fc, err } = useForecast()
  const { id } = useParams()
  const nav = useNavigate()
  const [pos, setPos] = useState('ALL')
  const [query, setQuery] = useState('')
  const [preview, setPreview] = useState<string | null>(null)
  const [threshold, setThreshold] = useState<number | null>(null)
  const [toast, setToast] = useState<string | null>(null)

  const visible = useMemo(() => (fc ? rankPlayers(fc.players, pos, query) : []), [fc, pos, query])
  const selectedId = id ? decodeURIComponent(id) : fc ? (rankPlayers(fc.players, 'ALL', '')[0] ? uid(rankPlayers(fc.players, 'ALL', '')[0]) : null) : null
  const shown = fc?.players.find((p) => uid(p) === (preview ?? selectedId))

  const say = (m: string) => {
    setToast(m)
    setTimeout(() => setToast(null), 1800)
  }
  const select = (u: string) => {
    setThreshold(null)
    nav(`/player/${encodeURIComponent(u)}`, { replace: true })
  }

  useEffect(() => {
    const on = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement
      if (t.tagName === 'INPUT' || t.tagName === 'SELECT' || !visible.length) return
      if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
        e.preventDefault()
        const i = Math.max(0, visible.findIndex((p) => uid(p) === selectedId))
        select(uid(visible[Math.max(0, Math.min(visible.length - 1, i + (e.key === 'ArrowDown' ? 1 : -1)))]))
      } else if (e.key === 'c' && selectedId) {
        nav(`/compare?p=${encodeURIComponent(selectedId)}`)
      }
    }
    window.addEventListener('keydown', on)
    return () => window.removeEventListener('keydown', on)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [visible, selectedId])

  if (err) return <Card className="p-6 text-sm">Could not load data: {err}. Run <code className="mono">uv run nflml export-web</code>.</Card>
  if (!fc) return <Card className="p-4"><DotAssemble label="loading forecasts" height={360} /></Card>
  if (!shown)
    return (
      <Card className="p-6 text-sm">
        <div className="text-lg font-light">No such player in this forecast</div>
        <p className="mt-2" style={{ color: 'var(--pylon-text-mid)' }}>The link may be from another week. Pick a forecast above, or <button className="underline" onClick={() => nav('/forecast')}>go to the ranked list</button>.</p>
      </Card>
    )

  const dist = distOf(shown)
  const accent = accentOf(shown)
  const band = bandOf(shown)
  const g = gameFor(fc, shown.team)
  const pAt = threshold != null && threshold > 0 ? probAtLeast(dist, threshold) : null
  const present = POSITIONS.filter((p) => fc.players.some((x) => x.pos === p))
  const copyLink = async () => {
    haptic()
    try {
      await navigator.clipboard.writeText(location.href)
      say('link copied')
    } catch {
      say('copy the address bar')
    }
  }
  const saveImage = () => {
    haptic()
    downloadCanvas(playerCard(shown, `${fc.season} week ${fc.week}`, !!fc.replay),`pylon-${shown.name.toLowerCase().replace(/\W+/g, '-')}-w${fc.week}.png`)
    say('image saved')
  }

  return (
    <div className="grid gap-4 lg:grid-cols-[340px_minmax(0,1fr)]">
      <Card className="flex max-h-[80vh] flex-col gap-3 p-3">
        <div className="flex flex-wrap gap-1.5 px-1 pt-1">
          {['ALL', ...present].map((p) => (
            <button
              key={p}
              onClick={() => setPos(p)}
              className="pill mono px-3 py-1 text-[11px]"
              style={{ background: pos === p ? (p === 'ALL' ? 'var(--pylon-text)' : POSITION_COLOR[p as keyof typeof POSITION_COLOR]) : undefined, color: pos === p ? '#0d0d0e' : 'var(--pylon-text-mid)' }}
              aria-pressed={pos === p}
            >
              {p}
            </button>
          ))}
        </div>
        <input
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="search player or team"
          className="card-inset mono px-4 py-2 text-xs outline-none"
          style={{ color: 'var(--pylon-text)' }}
          aria-label="Search players"
        />
        <div className="mono flex justify-between px-3 text-[10px]" style={{ color: 'var(--pylon-text-dim)' }} title="Ranked by expected points: the stack's forecast if active, times P(active)">
          <span>expected points</span>
          <span>↑↓ browse · c compare</span>
        </div>
        <PlayerList players={fc.players} selectedId={selectedId} onSelect={select} onPreview={setPreview} pos={pos} query={query} />
      </Card>

      <section className="flex min-w-0 flex-col gap-4">
        <Card className="p-5 lg:p-6">
          <div className="flex flex-wrap items-baseline gap-x-4 gap-y-1">
            <h1 className="text-3xl font-light tracking-tight">{shown.name}</h1>
            <span className="mono rounded-full px-2.5 py-0.5 text-[11px]" style={{ background: accent, color: '#0d0d0e' }}>{shown.pos}</span>
            {shown.status && <span className="mono text-xs" style={{ color: 'var(--pylon-warn)' }}>{shown.status}</span>}
            {preview && preview !== selectedId && <span className="label">preview</span>}
          </div>
          <div className="mono mt-1 text-[11px]" style={{ color: 'var(--pylon-text-mid)' }}>{g?.text ?? `${shown.team} vs ${shown.opp ?? '?'}`}</div>

          <div className="relative mt-2 h-[300px] sm:h-[400px]">
            <Field player={shown} threshold={threshold} onThreshold={setThreshold} />
            <div className="mono pointer-events-none absolute right-2 top-2 text-right text-[11px]" style={{ color: 'var(--pylon-text-mid)' }} aria-live="polite">
              {pAt != null ? (
                <>
                  <div className="big text-2xl" style={{ color: accent }}>{pct(pAt)}</div>
                  <div>chance of ≥ {threshold} pts</div>
                </>
              ) : (
                <div style={{ color: 'var(--pylon-text-dim)' }}>move across the field<br />for chance of ≥ X pts</div>
              )}
            </div>
            <div className="mono pointer-events-none absolute bottom-0 left-2 text-[10px]" style={{ color: 'var(--pylon-text-dim)' }}>
              brightest = 50% range, then 80%, 90% · left column = does not play ({pct(1 - shown.p_active)})
            </div>
          </div>
          <div className="mt-3 flex flex-wrap items-center gap-2">
            <button onClick={() => { haptic(); nav(`/compare?p=${encodeURIComponent(selectedId ?? '')}`) }} className="pill mono px-4 py-2 text-xs">compare</button>
            <button onClick={() => { haptic(); nav(`/lineup?s=${encodeURIComponent(selectedId ?? '')}`) }} className="pill mono px-4 py-2 text-xs">add to lineup</button>
            <button onClick={copyLink} className="pill mono px-4 py-2 text-xs">copy link</button>
            <button onClick={saveImage} className="pill mono px-4 py-2 text-xs">save image</button>
            <button onClick={() => window.dispatchEvent(new Event('pylon-tour'))} className="pill mono px-3 py-2 text-xs" style={{ color: 'var(--pylon-text-dim)' }}>how to read this</button>
            <span className="ml-auto"><ModelNote /></span>
          </div>
          <div className="mono mt-2 h-4 text-[11px]" style={{ color: 'var(--pylon-ok)' }} aria-live="polite">{toast}</div>
        </Card>

        <Card className="grid grid-cols-2 gap-6 p-5 sm:grid-cols-3 lg:grid-cols-6 lg:p-6">
          <Stat label="expected" value={shown.expected} sub="stack x P(active)" />
          <Stat label="if active" value={shown.stack} sub={`sim ${shown.sim_if_plays.toFixed(1)}`} />
          <Stat label="P(active)" value={Math.round(shown.p_active * 100)} digits={0} suffix="%" sub={shown.status ?? 'no report flag'} />
          <Stat label="consensus" value={shown.ecr_pts} sub={shown.ecr_rank != null ? `rank ${shown.ecr_rank.toFixed(0)}` : 'unranked'} />
          <Stat label="50% range" value={null} text={`${band.lo50.toFixed(0)}–${band.hi50.toFixed(0)}`} sub="when active" />
          <Stat label="90% range" value={null} text={`${band.lo90.toFixed(0)}–${band.hi90.toFixed(0)}`} sub="when active" />
        </Card>
      </section>
    </div>
  )
}
