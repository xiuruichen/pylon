import { useMemo, useState } from 'react'
import { Card, DotAssemble, ModelNote } from '../components/ui'
import { type GamesData, loadGames } from '../lib/data'
import { useResource } from '../lib/store'

const NAME: Record<string, [string, string]> = {
  vegas: ['Vegas line', '#ffc857'],
  ridge_market: ['ridge + line', '#8b7bff'],
  gbm_market: ['GBM + line', '#8b7bff'],
  gbm_free: ['GBM, football only', '#2ee6c2'],
  ridge_free: ['ridge, football only', '#2ee6c2'],
  elo: ['Elo', '#9a9aa8'],
  home_edge: ['home edge only', '#666672'],
}
const sgn = (v: number, d = 1) => (v >= 0 ? '+' : '') + v.toFixed(d)

/** A row of dots; the first round(p*N) are lit. p is the home win probability, so the lit run reads as "how much of the room the home team owns". */
function DotBar({ p, color, n = 12 }: { p: number; color: string; n?: number }) {
  const on = Math.round(p * n)
  return (
    <span className="inline-flex items-center gap-[3px]" role="img" aria-label={`${Math.round(p * 100)} percent`}>
      {Array.from({ length: n }, (_, i) => (
        <i key={i} className="block h-[7px] w-[7px] rounded-full" style={{ background: i < on ? color : 'rgb(255 255 255 / 0.08)' }} />
      ))}
    </span>
  )
}

/** A rating on a points scale with its posterior uncertainty drawn as a soft cloud of dots: dim where the rating is unlikely. */
function RatingRow({ label, v, sd, color, span = 8 }: { label: string; v: number; sd: number; color: string; span?: number }) {
  const N = 33
  const pdf = (x: number) => Math.exp(-0.5 * ((x - v) / sd) ** 2)
  return (
    <div className="grid grid-cols-[84px_minmax(0,1fr)_78px] items-center gap-2 sm:grid-cols-[110px_minmax(0,1fr)_92px] sm:gap-3">
      <span className="mono truncate text-[11px]" style={{ color: 'var(--pylon-text-mid)' }}>{label}</span>
      <span className="relative flex min-w-0 items-center" aria-hidden>
        {Array.from({ length: N }, (_, i) => {
          const x = -span + (2 * span * i) / (N - 1)
          const a = pdf(x)
          return (
            <i key={i} className="flex aspect-square min-w-0 max-w-[12px] flex-1 items-center justify-center">
              <b className="block aspect-square rounded-full" style={{ width: `${40 + 60 * a}%`, background: color, opacity: 0.08 + 0.92 * a }} />
            </i>
          )
        })}
        <u className="absolute left-1/2 top-[-4px] bottom-[-4px] w-px" style={{ background: 'rgb(255 255 255 / 0.18)' }} />
      </span>
      <span className="mono text-right text-[11px]"><b className="font-medium">{sgn(v)}</b> ± {sd.toFixed(1)}</span>
    </div>
  )
}

function Matchup({ G, sel }: { G: GamesData; sel: string | null }) {
  const R = G.ratings
  const game = G.forecast.games.find((g) => g.game_id === sel)
  if (!R || !game) return <div className="mono text-xs" style={{ color: 'var(--pylon-text-dim)' }}>no ratings for this game</div>
  const m = R.games.find((x) => x.home === game.home && x.away === game.away)
  const H = R.teams[game.home]
  const A = R.teams[game.away]
  if (!m || !H || !A) return <div className="mono text-xs" style={{ color: 'var(--pylon-text-dim)' }}>no ratings for this game</div>
  return (
    <div className="flex flex-col gap-3">
      <RatingRow label={`${game.home} offense`} v={H.off} sd={H.off_sd} color="#2ee6c2" />
      <RatingRow label={`${game.away} defense`} v={A.def} sd={A.def_sd} color="#ff7ac6" />
      <RatingRow label={`${game.away} offense`} v={A.off} sd={A.off_sd} color="#4aa8ff" />
      <RatingRow label={`${game.home} defense`} v={H.def} sd={H.def_sd} color="#ffc857" />
      <div className="mono mt-1 text-[11px]" style={{ color: 'var(--pylon-text-mid)' }}>
        expected points: {game.home} <b className="font-medium">{m.mu_home.toFixed(1)}</b> · {game.away} <b className="font-medium">{m.mu_away.toFixed(1)}</b> · home margin <b className="font-medium">{sgn(m.mu_home - m.mu_away)}</b> ± {m.sd_margin.toFixed(1)}
      </div>
    </div>
  )
}

function EvalCard({ e, title }: { e: NonNullable<GamesData['eval']['dev']>; title: string }) {
  const names = ['vegas', 'ridge_market', 'gbm_market', 'gbm_free', 'ridge_free', 'elo', 'home_edge'].filter((n) => e.models[n])
  const lo = 0.6
  const hi = 0.7
  return (
    <div>
      <div className="flex items-baseline gap-3"><span className="text-sm">{title}</span><span className="mono text-[10px]" style={{ color: 'var(--pylon-text-dim)' }}>{e.n_games.toLocaleString()} games</span></div>
      <div className="mt-2 flex flex-col gap-1.5">
        {names.map((n) => {
          const m = e.models[n]
          const d = m.vs_vegas
          const on = Math.max(1, Math.round(((m.logloss - lo) / (hi - lo)) * 30))
          return (
            <div key={n} className="grid grid-cols-[96px_minmax(0,1fr)_40px_52px] items-center gap-2 sm:grid-cols-[130px_minmax(0,1fr)_46px_64px] sm:gap-3">
              <span className="mono truncate text-[11px]" style={{ color: 'var(--pylon-text-mid)' }}>{NAME[n]?.[0] ?? n}</span>
              <span className="flex min-w-0 gap-[2px] sm:gap-[3px]" aria-hidden>
                {Array.from({ length: 30 }, (_, i) => (<i key={i} className="block aspect-square min-w-0 max-w-[7px] flex-1 rounded-full" style={{ background: i < on ? NAME[n]?.[1] : 'rgb(255 255 255 / 0.07)' }} />))}
              </span>
              <b className="mono text-right text-xs font-medium">{m.logloss.toFixed(3)}</b>
              <em className="mono text-right text-[10px] not-italic" style={{ color: 'var(--pylon-text-dim)' }} title={d ? `gap to Vegas, 95% interval ${sgn(d[1], 3)} to ${sgn(d[2], 3)}` : undefined}>{d ? sgn(d[0], 3) : ''}</em>
            </div>
          )
        })}
      </div>
    </div>
  )
}

export function Games() {
  const { data: G, err } = useResource(loadGames)
  const [sel, setSel] = useState<string | null>(null)
  const games = useMemo(() => (G ? [...G.forecast.games].sort((a, b) => (a.gameday + (a.gametime_et ?? '')).localeCompare(b.gameday + (b.gametime_et ?? ''))) : []), [G])
  if (err) return <Card className="p-6 text-sm">Could not load games: {err}</Card>
  if (!G) return <Card className="p-4"><DotAssemble label="loading games" height={320} /></Card>
  const cur = sel ?? games[0]?.game_id ?? null
  const f = G.forecast
  return (
    <div className="grid gap-4 xl:grid-cols-[minmax(0,1.7fr)_minmax(0,1fr)]">
      <Card className="min-w-0 p-5 lg:p-6">
        <div className="flex flex-wrap items-baseline gap-x-3">
          <h1 className="text-2xl font-light">Week {f.week} games</h1>
          <span className="mono text-[10px]" style={{ color: 'var(--pylon-text-dim)' }}>home win probability, lit dots out of 12</span>
        </div>
        <div className="mt-4 hidden grid-cols-[128px_repeat(3,minmax(0,1fr))_84px_72px] gap-3 px-3 md:grid">
          {['game', 'Vegas', 'model', 'Elo', 'margin V / m', 'total V / m'].map((h) => (<span key={h} className="label">{h}</span>))}
        </div>
        <div className="mt-1 flex flex-col gap-1">
          {games.map((g) => {
            const m = g.models
            const on = g.game_id === cur
            return (
              <button key={g.game_id} onClick={() => setSel(g.game_id)} aria-pressed={on} className="press grid grid-cols-1 items-center gap-2 rounded-2xl px-3 py-2.5 text-left md:grid-cols-[128px_repeat(3,minmax(0,1fr))_84px_72px] md:gap-3" style={{ background: on ? 'var(--pylon-raised)' : 'transparent', boxShadow: on ? 'var(--pylon-edge)' : 'none' }}>
                <span className="whitespace-nowrap text-sm">{g.away} <span style={{ color: 'var(--pylon-text-dim)' }}>@</span> {g.home}<span className="mono ml-2 text-[10px]" style={{ color: 'var(--pylon-text-dim)' }}>{g.gameday.slice(5)}</span></span>
                <span className="flex items-center gap-2"><span className="label w-14 md:hidden">Vegas</span><DotBar p={m.vegas.p_home} color="#ffc857" /><b className="mono text-[11px] font-medium">{Math.round(m.vegas.p_home * 100)}</b></span>
                <span className="flex items-center gap-2"><span className="label w-14 md:hidden">model</span><DotBar p={m.ridge_free.p_home} color="#2ee6c2" /><b className="mono text-[11px] font-medium">{Math.round(m.ridge_free.p_home * 100)}</b></span>
                <span className="flex items-center gap-2"><span className="label w-14 md:hidden">Elo</span><DotBar p={m.elo.p_home} color="#9a9aa8" /><b className="mono text-[11px] font-medium">{Math.round(m.elo.p_home * 100)}</b></span>
                <span className="mono text-[11px]"><span className="label mr-2 md:hidden">margin</span><b className="font-medium">{sgn(m.vegas.mu_margin)}</b> / {sgn(m.ridge_free.mu_margin)}</span>
                <span className="mono text-[11px]"><span className="label mr-2 md:hidden">total</span><b className="font-medium">{g.total_line}</b> / {m.ridge_free.mu_total.toFixed(1)}</span>
              </button>
            )
          })}
        </div>
        <div className="mono mt-4 text-[10px]" style={{ color: 'var(--pylon-text-dim)' }}>
          model = ridge on play-by-play features, football only (no betting line). Margin and total show Vegas (V) then model (m); margin is for the home team. Archived {f.generated_at?.slice(0, 16).replace('T', ' ')} UTC, before kickoff · sha256 {G.sha256.slice(0, 10)}… <ModelNote />
        </div>
      </Card>

      <div className="flex min-w-0 flex-col gap-4">
        <Card className="p-5 lg:p-6">
          <div className="label">matchup</div>
          <div className="mt-1 mb-4 text-lg font-light">{games.find((g) => g.game_id === cur)?.away} @ {games.find((g) => g.game_id === cur)?.home}</div>
          <Matchup G={G} sel={cur} />
          <p className="mono mt-4 text-[10px]" style={{ color: 'var(--pylon-text-dim)' }}>
            Points-only dynamic Bayesian filter fitted on earlier seasons and run through this season's results. Each cloud is a rating in points per game against the league average with its posterior uncertainty: the wider the cloud, the less sure. Positive offense is good; positive defense means it allows more points. Exploratory; not part of the frozen live record.
          </p>
        </Card>
        <Card className="flex flex-col gap-5 p-5 lg:p-6">
          <div className="label">walk-forward log loss, lower is better · gap to Vegas</div>
          {G.eval.dev && <EvalCard e={G.eval.dev} title={`Development ${G.eval.dev.seasons[0]}–${G.eval.dev.seasons.at(-1)}`} />}
          {G.eval.locked && <EvalCard e={G.eval.locked} title="Locked 2025, scored once" />}
          <p className="mono text-[10px]" style={{ color: 'var(--pylon-text-dim)' }}>Football features beat Elo but trail the Vegas line; adding the line to them ties it and never beats it. Every number is walk-forward and leakage-tested.</p>
        </Card>
      </div>
    </div>
  )
}
