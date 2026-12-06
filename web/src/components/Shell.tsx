import { type ReactNode, useEffect, useState } from 'react'
import { NavLink } from 'react-router-dom'
import { haptic } from '../lib/capability'
import { useForecast } from '../lib/store'
import { Palette, SCREENS } from './Palette'
import { Tour } from './Tour'

const NAV = SCREENS.filter((s) => s.to !== '/compare') // compare is reached from a player, not the rail

export function Shell({ children }: { children: ReactNode }) {
  const { index, file, setFile } = useForecast()
  const [palette, setPalette] = useState(false)
  useEffect(() => {
    const on = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement
      const typing = t.tagName === 'INPUT' || t.tagName === 'TEXTAREA' || t.tagName === 'SELECT'
      if ((e.key === 'k' && (e.ctrlKey || e.metaKey)) || (e.key === '/' && !typing)) {
        e.preventDefault()
        setPalette((o) => !o)
      }
    }
    window.addEventListener('keydown', on)
    return () => window.removeEventListener('keydown', on)
  }, [])
  return (
    <div className="dots-bg flex min-h-screen flex-col lg:flex-row">
      <aside className="sticky top-0 z-30 hidden h-screen w-[84px] shrink-0 flex-col items-center gap-2 py-5 lg:flex" aria-label="Screens">
        <div className="mono mb-3 text-[10px] tracking-[0.35em]" style={{ writingMode: 'vertical-rl' }}>PYLON</div>
        {NAV.map((s) => (
          <NavLink
            key={s.to}
            to={s.to}
            title={s.hint}
            className="press mono flex h-12 w-14 items-center justify-center rounded-2xl text-[10px]"
            style={({ isActive }) => ({ background: isActive ? 'var(--pylon-raised)' : 'transparent', boxShadow: isActive ? 'var(--pylon-edge)' : 'none', color: isActive ? 'var(--pylon-text)' : 'var(--pylon-text-dim)' })}
          >
            {s.label}
          </NavLink>
        ))}
        <button onClick={() => setPalette(true)} className="pill mono mt-auto h-10 w-14 text-[10px]" style={{ color: 'var(--pylon-text-mid)' }} aria-label="Search (press slash)">/ find</button>
      </aside>

      <div className="flex min-w-0 flex-1 flex-col pb-20 lg:pb-0">
        <header className="flex flex-wrap items-center gap-3 px-4 py-4 lg:px-6">
          <div className="mono text-sm tracking-[0.3em] lg:hidden">PYLON</div>
          <select
            value={file ?? ''}
            onChange={(e) => setFile(e.target.value)}
            className="pill mono max-w-[60vw] px-3 py-1.5 text-xs"
            style={{ color: 'var(--pylon-text)' }}
            aria-label="Forecast"
          >
            {index?.forecasts.map((f) => (
              <option key={f.file} value={f.file}>
                {f.season} week {f.week} · {f.model_version}{f.replay ? ' · replay' : ' · live'}
              </option>
            ))}
          </select>
          <button onClick={() => setPalette(true)} className="pill mono ml-auto px-3 py-1.5 text-xs lg:hidden" aria-label="Search">find</button>
          <span className="mono ml-auto hidden text-[10px] lg:inline" style={{ color: 'var(--pylon-text-dim)' }}>press / to jump anywhere</span>
        </header>
        <main className="min-w-0 flex-1 px-4 pb-8 lg:px-6">{children}</main>
        <footer className="mono px-6 pb-6 text-[10px]" style={{ color: 'var(--pylon-text-dim)' }}>
          Exploratory model output, not advice. <a className="underline" href="./classic/index.html">classic dashboard</a> · <a className="underline" href="https://github.com/xiuruichen/pylon">source</a>
        </footer>
      </div>

      <nav className="fixed inset-x-0 bottom-0 z-40 flex justify-around gap-1 px-2 pb-[max(8px,env(safe-area-inset-bottom))] pt-2 lg:hidden" style={{ background: 'linear-gradient(transparent, var(--pylon-page) 35%)' }} aria-label="Screens">
        {NAV.map((s) => (
          <NavLink
            key={s.to}
            to={s.to}
            onClick={() => haptic(6)}
            className="press mono min-w-0 flex-1 truncate rounded-2xl px-1 py-2.5 text-center text-[10px]"
            style={({ isActive }) => ({ background: isActive ? 'var(--pylon-raised)' : 'var(--pylon-surface)', boxShadow: 'var(--pylon-edge)', color: isActive ? 'var(--pylon-text)' : 'var(--pylon-text-dim)' })}
          >
            {s.label}
          </NavLink>
        ))}
      </nav>
      <Palette open={palette} onClose={() => setPalette(false)} />
      <Tour />
    </div>
  )
}
