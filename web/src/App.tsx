import { useState } from 'react'
import { DotOrb } from './three/DotOrb'
import { POSITIONS, POSITION_COLOR, type Position } from './lib/positions'

// U0 material test page. Real screens (Slate, Players, Outcome Field, ...) replace this in U1+.
export default function App() {
  const [pos, setPos] = useState<Position>('RB')
  const [theme, setTheme] = useState<'dark' | 'light'>('dark')
  return (
    <div data-theme={theme} style={{ background: 'var(--pylon-page)', color: 'var(--pylon-text)' }} className="min-h-full">
      <header className="flex items-center justify-between px-8 py-6">
        <div className="mono tracking-[0.3em] text-sm">PYLON</div>
        <button
          onClick={() => setTheme(theme === 'dark' ? 'light' : 'dark')}
          className="mono rounded-full px-4 py-2 text-xs"
          style={{ background: 'var(--pylon-raised)', boxShadow: 'var(--pylon-edge)' }}
        >
          {theme}
        </button>
      </header>
      <main className="mx-auto grid max-w-5xl gap-6 px-8 pb-16 md:grid-cols-[1.2fr_1fr]">
        <section
          className="relative h-[460px] overflow-hidden"
          style={{ background: 'var(--pylon-panel)', borderRadius: 'var(--pylon-radius)', boxShadow: 'var(--pylon-edge)' }}
        >
          <DotOrb key={pos} color={POSITION_COLOR[pos]} />
          <div className="mono pointer-events-none absolute bottom-5 left-6 text-xs" style={{ color: 'var(--pylon-text-dim)' }}>
            material test · move the cursor
          </div>
        </section>
        <section className="flex flex-col justify-between gap-6">
          <div>
            <div className="mono text-xs" style={{ color: 'var(--pylon-text-dim)' }}>WEEK 13 · STACKER-V2</div>
            <div className="mt-2 text-7xl font-light tracking-tight">4.47</div>
            <div className="mono mt-1 text-xs" style={{ color: 'var(--pylon-text-mid)' }}>MAE vs 4.73 calibrated consensus</div>
          </div>
          <div className="flex flex-wrap gap-2">
            {POSITIONS.map((p) => (
              <button
                key={p}
                onClick={() => setPos(p)}
                className="mono rounded-full px-4 py-2 text-xs transition-transform active:scale-95"
                style={{
                  background: p === pos ? POSITION_COLOR[p] : 'var(--pylon-raised)',
                  color: p === pos ? '#0d0d0e' : 'var(--pylon-text-mid)',
                  boxShadow: 'var(--pylon-edge)',
                }}
              >
                {p}
              </button>
            ))}
          </div>
        </section>
      </main>
    </div>
  )
}
