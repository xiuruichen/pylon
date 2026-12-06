import { useEffect, useState } from 'react'
import { useLocation } from 'react-router-dom'

const KEY = 'pylon-tour-done'
const STEPS = [
  { t: 'Each dot is a possible outcome', d: 'The cloud is the simulated games for this player (1,000 in a live forecast). Taller columns are likelier scores. The separate left column is the chance the player does not play.' },
  { t: 'Brightness is how sure we are', d: 'The brightest dots sit inside the 50% range, then 80%, then 90%. In backtests (2024 to 2026) the 90% range held the real score 89% of the time overall, a little less for quarterbacks (84%).' },
  { t: 'Move across the field', d: 'Your pointer sets a threshold. The number in the corner is the chance this player scores at least that much.' },
  { t: 'Compare and build', d: 'Press C on a player to compare up to three, or open Lineup to see the chance a whole lineup clears a score. Press / any time to jump to any player.' },
]

/** First-run walkthrough of the Forecast screen. Skippable; remembered in localStorage; `?tour=1` or the palette replays it. */
export function Tour() {
  const loc = useLocation()
  const [step, setStep] = useState<number | null>(null)
  useEffect(() => {
    const replay = () => setStep(0)
    window.addEventListener('pylon-tour', replay)
    return () => window.removeEventListener('pylon-tour', replay)
  }, [])
  useEffect(() => {
    let done = false
    try {
      done = localStorage.getItem(KEY) === '1'
    } catch {
      done = true
    }
    if (!done && (loc.pathname === '/forecast' || loc.pathname.startsWith('/player/'))) {
      const t = setTimeout(() => setStep((s) => s ?? 0), 1200)
      return () => clearTimeout(t)
    }
  }, [loc.pathname])
  if (step == null) return null
  const close = () => {
    try {
      localStorage.setItem(KEY, '1')
    } catch {
      /* private mode */
    }
    setStep(null)
  }
  const s = STEPS[step]
  return (
    <div className="fixed inset-x-0 bottom-24 z-[65] flex justify-center px-4 lg:bottom-8" role="dialog" aria-label="Walkthrough">
      <div className="card rise w-full max-w-md p-5">
        <div className="label">{step + 1} of {STEPS.length}</div>
        <div className="mt-1 text-lg font-light">{s.t}</div>
        <p className="mt-1 text-sm" style={{ color: 'var(--pylon-text-mid)' }}>{s.d}</p>
        <div className="mt-4 flex items-center gap-2">
          <button onClick={close} className="pill mono px-3 py-1.5 text-xs" style={{ color: 'var(--pylon-text-mid)' }}>skip</button>
          <button
            onClick={() => (step + 1 >= STEPS.length ? close() : setStep(step + 1))}
            className="pill mono ml-auto px-4 py-1.5 text-xs"
            style={{ background: 'var(--pylon-text)', color: '#0d0d0e' }}
            autoFocus
          >
            {step + 1 >= STEPS.length ? 'done' : 'next'}
          </button>
        </div>
      </div>
    </div>
  )
}
