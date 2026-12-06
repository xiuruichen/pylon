import { Suspense, lazy } from 'react'
import { Card, DotAssemble } from '../components/ui'
import { useCapability } from '../lib/capability'
import { type CalBin, GAP_PER_DOT, meanAbsGap } from '../lib/calibration'
import { type RecordData, loadRecord } from '../lib/data'
import { useResource } from '../lib/store'

const CalibrationField = lazy(() => import('../three/CalibrationField').then((m) => ({ default: m.CalibrationField })))

const f3 = (v: number) => v.toFixed(3)
const pct = (v: number) => `${Math.round(v * 100)}%`
const ci = (a: number[]) => a.map((v) => v.toFixed(3)).join(' · ')

/** Flat twin of the calibration landscape: the same dot columns, seen from the front. */
function CalibrationFlat({ model, rate }: { model: CalBin[]; rate: CalBin[] }) {
  const W = 1000
  const H = 300
  const row = (bins: CalBin[], y0: number, color: string) =>
    bins.flatMap((b, i) => {
      const gap = b.obs - b.pred
      const n = Math.round(Math.abs(gap) / GAP_PER_DOT)
      return Array.from({ length: n }, (_, k) => (
        <circle key={`${y0}-${i}-${k}`} cx={40 + b.pred * (W - 80)} cy={y0 + (gap >= 0 ? -1 : 1) * (k + 0.5) * 7.5} r={3} fill={gap >= 0 ? color : '#ff9a6b'} opacity={1 - 0.55 * (k / Math.max(n, 1))} />
      ))
    })
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label="Calibration of play probability: dots above the line mean players played more often than predicted">
      <line x1={20} x2={W - 20} y1={80} y2={80} stroke="#fff" opacity={0.2} />
      <line x1={20} x2={W - 20} y1={215} y2={215} stroke="#fff" opacity={0.2} />
      {row(model, 80, '#2ee6c2')}
      {row(rate, 215, '#9a9aa8')}
      <text x={24} y={22} fontSize="13" fill="#2ee6c2" fontFamily="ui-monospace, monospace">learned P(active)</text>
      <text x={24} y={160} fontSize="13" fill="#9a9aa8" fontFamily="ui-monospace, monospace">appearance rate</text>
      <text x={24} y={H - 6} fontSize="12" fill="rgb(232 230 225 / 0.4)" fontFamily="ui-monospace, monospace">predicted chance to play: low</text>
      <text x={W - 24} y={H - 6} fontSize="12" textAnchor="end" fill="rgb(232 230 225 / 0.4)" fontFamily="ui-monospace, monospace">high</text>
    </svg>
  )
}

function CoverageRow({ label, nominal, got, color }: { label: string; nominal: number; got: number; color: string }) {
  const N = 20
  return (
    <div className="grid grid-cols-[92px_minmax(0,1fr)_34px_38px] items-center gap-2 sm:grid-cols-[110px_minmax(0,1fr)_52px_52px] sm:gap-3">
      <span className="mono truncate text-[11px]" style={{ color: 'var(--pylon-text-mid)' }}>{label}</span>
      <span className="flex min-w-0 gap-[2px] sm:gap-[3px]" aria-hidden>
        {Array.from({ length: N }, (_, i) => (
          <i key={i} className="block aspect-square min-w-0 max-w-[9px] flex-1 rounded-full" style={{ background: i < Math.round(got * N) ? color : 'rgb(255 255 255 / 0.07)', outline: i === Math.round(nominal * N) - 1 ? '1px solid rgb(255 255 255 / 0.6)' : 'none', outlineOffset: 1 }} />
        ))}
      </span>
      <span className="mono text-right text-[10px]" style={{ color: 'var(--pylon-text-dim)' }}>of {pct(nominal)}</span>
      <b className="mono text-right text-xs font-medium">{pct(got)}</b>
    </div>
  )
}

function Ladder({ R }: { R: RecordData }) {
  const lo = Math.min(...R.ladder.map((r) => r.mae)) - 0.05
  const hi = Math.max(...R.ladder.map((r) => r.mae)) + 0.02
  return (
    <div className="flex flex-col gap-1.5">
      {R.ladder.map((r) => {
        const on = Math.max(1, Math.round(((hi - r.mae) / (hi - lo)) * 24)) // shorter error = more dots
        const best = r.name === 'stacker'
        return (
          <div key={r.name} className="grid grid-cols-[96px_minmax(0,1fr)_46px] items-center gap-2 sm:grid-cols-[130px_minmax(0,1fr)_52px_52px_52px] sm:gap-3">
            <span className="mono truncate text-[11px]" style={{ color: best ? '#2ee6c2' : 'var(--pylon-text-mid)' }}>{r.name}</span>
            <span className="flex min-w-0 gap-[2px] sm:gap-[3px]" aria-hidden>
              {Array.from({ length: 24 }, (_, i) => (<i key={i} className="block aspect-square min-w-0 max-w-[8px] flex-1 rounded-full" style={{ background: i < on ? (best ? '#2ee6c2' : '#9a9aa8') : 'rgb(255 255 255 / 0.07)' }} />))}
            </span>
            <b className="mono text-right text-xs font-medium">{f3(r.mae)}</b>
            <span className="mono hidden text-right text-[10px] sm:block" style={{ color: 'var(--pylon-text-dim)' }}>{f3(r.rmse)}</span>
            <span className="mono hidden text-right text-[10px] sm:block" style={{ color: 'var(--pylon-text-dim)' }}>{f3(r.spearman)}</span>
          </div>
        )
      })}
      <div className="mono grid grid-cols-[96px_minmax(0,1fr)_46px] gap-2 text-[9px] sm:grid-cols-[130px_minmax(0,1fr)_52px_52px_52px] sm:gap-3" style={{ color: 'var(--pylon-text-dim)' }}><span /><span>more dots = smaller error</span><span className="text-right">MAE</span><span className="hidden text-right sm:block">RMSE</span><span className="hidden text-right sm:block">rank</span></div>
    </div>
  )
}

const Table = ({ head, rows }: { head: string[]; rows: (string | number)[][] }) => (
  <div className="overflow-x-auto">
    <table className="mono w-full text-[11px]">
      <thead><tr>{head.map((h) => (<th key={h} className="label whitespace-nowrap px-2 py-1.5 text-left font-normal">{h}</th>))}</tr></thead>
      <tbody>
        {rows.map((r, i) => (<tr key={i} style={{ borderTop: '1px solid var(--pylon-hairline)' }}>{r.map((c, j) => (<td key={j} className="whitespace-nowrap px-2 py-2" style={{ color: j === 0 ? 'var(--pylon-text)' : 'var(--pylon-text-mid)' }}>{c}</td>))}</tr>))}
        {rows.length === 0 && <tr><td colSpan={head.length} className="px-2 py-3" style={{ color: 'var(--pylon-text-dim)' }}>none yet</td></tr>}
      </tbody>
    </table>
  </div>
)

const H = ({ children }: { children: React.ReactNode }) => <h2 className="text-lg font-light">{children}</h2>
const P = ({ children }: { children: React.ReactNode }) => <p className="mt-2 text-sm leading-relaxed" style={{ color: 'var(--pylon-text-mid)' }}>{children}</p>

export function Record() {
  const { data: R, err } = useResource(loadRecord)
  const cap = useCapability()
  if (err) return <Card className="p-6 text-sm">Could not load the track record: {err}. It needs the local data directory when exported.</Card>
  if (!R) return <Card className="p-4"><DotAssemble label="loading record" height={320} /></Card>
  const { model, rate } = R.p_active_calibration
  const nominal = [0.5, 0.8, 0.9, 0.95]
  return (
    <div className="mx-auto flex max-w-[1180px] flex-col gap-4">
      <Card className="p-5 lg:p-7">
        <H>Track record</H>
        <P>Every number is walk-forward: each season is predicted only from earlier seasons, and the simulator is refit yearly. Backtest results are exploratory unless marked; the locked test and the live holdout are the confirmatory evidence.</P>
      </Card>

      <Card className="p-5 lg:p-7">
        <div className="label">calibration landscape</div>
        <H>Do the probabilities mean what they say?</H>
        <P>Each column is a group of players given the same chance to play. Its height is how far the real rate was from the prediction (one dot is half a percentage point). A calibrated forecast is a flat plane. The learned model's mean gap is {(meanAbsGap(model) * 100).toFixed(1)} points; the appearance-rate baseline's is {(meanAbsGap(rate) * 100).toFixed(1)}. Orange hangs below the plane: players played less often than predicted.</P>
        <div className="mt-3 h-[260px] sm:h-[340px]">
          {cap.rich ? (
            <Suspense fallback={<DotAssemble label="building landscape" height={340} />}><CalibrationField model={model} rate={rate} /></Suspense>
          ) : (
            <CalibrationFlat model={model} rate={rate} />
          )}
        </div>
        <div className="mt-5 flex flex-col gap-2">
          <div className="label">interval coverage: how often the real score landed inside</div>
          {nominal.map((n, i) => (<CoverageRow key={n} label={`conformal ${pct(n)}`} nominal={n} got={R.bands.conf[i]} color="#2ee6c2" />))}
          <CoverageRow label="raw sim 50%" nominal={0.5} got={R.bands.raw50} color="#9a9aa8" />
          <CoverageRow label="raw sim 90%" nominal={0.9} got={R.bands.raw90} color="#9a9aa8" />
          <div className="mono text-[10px]" style={{ color: 'var(--pylon-text-dim)' }}>
            90% coverage by position: {Object.entries(R.coverage_by_position_90).map(([k, v]) => `${k} ${pct(v)}`).join(' · ')}. Play probability AUC {f3(R.p_active.auc)} against {f3(R.p_active.auc_rate)} for appearance rate.
          </div>
        </div>
      </Card>

      <Card className="p-5 lg:p-7">
        <H>Point accuracy</H>
        <P>{R.ladder_note}</P>
        <div className="mt-4"><Ladder R={R} /></div>
        <P>Stack against calibrated consensus: mean absolute error difference <b className="font-medium" style={{ color: '#2ee6c2' }}>{ci(R.stack_vs_ecr)}</b> (point · 95% interval low · high).</P>
      </Card>

      <Card className="p-5 lg:p-7">
        <H>Locked, pre-registered test · {R.locked.seasons}</H>
        <P>Simulator MAE <b className="font-medium">{f3(R.locked.sim_mae)}</b> against consensus <b className="font-medium">{f3(R.locked.ecr_mae)}</b> (difference {ci(R.locked.diff)}). Run once from a frozen config. A large part of that margin (about 40%) is a stale consensus-to-points curve; against a recalibrated consensus the gap is -0.120 [-0.170, -0.070]. Consensus still ranks players better than the simulator alone.</P>
      </Card>

      <Card className="p-5 lg:p-7">
        <H>Mock-live replay <span className="mono ml-2 text-[10px]" style={{ color: 'var(--pylon-text-dim)' }}>production path, future hidden</span></H>
        <P>The exact live forecast code was run on past weeks with every later result hidden, archived with a SHA-256, then scored. Exploratory: these seasons were seen in development.</P>
        <div className="mt-3"><Table head={['season · weeks', 'players', 'stack MAE', 'consensus MAE', 'difference (95% CI)', 'weeks won', '90% cover']} rows={R.replay.map((r) => [`${r.season} · ${r.weeks}`, r.rows, f3(r.stack), f3(r.consensus), ci(r.diff), `${r.weeks_won}/${r.weeks_scored}`, pct(r.cov90)])} /></div>
      </Card>

      <Card className="p-5 lg:p-7">
        <H>Live record <span className="mono ml-2 text-[10px]" style={{ color: 'var(--pylon-text-dim)' }}>prospective</span></H>
        <P>Forecasts are archived before kickoff with a SHA-256 and scored only on games that kicked off after the archive. Weeks 13 to 18 of 2026 are pre-registered. For Week 13 two models were archived: stacker-v1 first, then stacker-v2 (the model behind the frozen tag).</P>
        <div className="mt-3"><Table head={['week', 'model', 'archived (UTC)', 'sha256', 'result']} rows={R.live.map((l) => [`${l.season} wk ${l.week}`, l.model, l.generated_at.slice(0, 16).replace('T', ' '), `${l.sha256.slice(0, 10)}…`, l.scored ? `stack ${f3(l.scored.stack)} vs consensus ${f3(l.scored.consensus)}` : 'awaiting results'])} /></div>
      </Card>

      <Card className="p-5 lg:p-7">
        <H>Not demonstrated</H>
        <ul className="mt-2 list-disc pl-5 text-sm leading-relaxed" style={{ color: 'var(--pylon-text-mid)' }}>
          <li>A lineup win-rate edge: the stacker's lineups beat consensus lineups 50.4% of the time over 504 team-weeks (2024 to 2026), which is indistinguishable from 50%.</li>
          <li>TE, kicker and defense are not modeled.</li>
          <li>A market-free game simulator built from play-level components: tested, failed its validation rule against ridge (0.6388 against 0.6072 log loss in 2024), not frozen.</li>
          <li>The Decide screen and the Matchup panel are exploratory model output, not advice and not part of the frozen live record.</li>
          <li>Validation seasons were seen during development.</li>
        </ul>
      </Card>

      <Card className="p-5 lg:p-7">
        <H>How a forecast is made</H>
        <ul className="mt-2 list-disc pl-5 text-sm leading-relaxed" style={{ color: 'var(--pylon-text-mid)' }}>
          <li><b className="font-medium" style={{ color: 'var(--pylon-text)' }}>Game script.</b> Vegas lines anchor simulated scores for each game; plays and pass rate follow the simulated margin, so a team that trails throws more.</li>
          <li><b className="font-medium" style={{ color: 'var(--pylon-text)' }}>Who gets the ball.</b> Targets and carries are split among the pre-game roster with random shares around recent usage; touchdowns follow touches and position-specific goal-line rates.</li>
          <li><b className="font-medium" style={{ color: 'var(--pylon-text)' }}>What they do with it.</b> Catches, yards and TDs are simulated per player; a quarterback's passing line is the sum of the lines of the receivers on the same team.</li>
          <li><b className="font-medium" style={{ color: 'var(--pylon-text)' }}>Stack.</b> A per-position stack combines the simulator with free FantasyPros consensus, consensus rank and recent form.</li>
          <li><b className="font-medium" style={{ color: 'var(--pylon-text)' }}>Will the player be active?</b> A learned model reads the injury report, practice participation, recent usage and consensus, and converts the forecast to expected points.</li>
          <li><b className="font-medium" style={{ color: 'var(--pylon-text)' }}>Honest ranges.</b> The 50% and 90% ranges come from errors on earlier seasons, so overall they cover about as often as they claim (quarterback ranges run slightly narrow).</li>
        </ul>
        <P><b className="font-medium" style={{ color: 'var(--pylon-text)' }}>What to trust.</b> The stack beat calibrated consensus on point error in walk-forward tests and ties it at ranking. It has not been shown to win fantasy lineups. Treat it as a well-calibrated second opinion, not a guarantee.</P>
      </Card>
    </div>
  )
}
