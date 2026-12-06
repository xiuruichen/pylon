import { useEffect, useMemo, useRef, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { uid } from '../lib/data'
import { POSITION_COLOR, isPosition } from '../lib/positions'
import { useForecast } from '../lib/store'

interface Item {
  key: string
  label: string
  hint: string
  color?: string
  go: () => void
}

export const SCREENS = [
  { to: '/forecast', label: 'Forecast', hint: 'player outcomes' },
  { to: '/compare', label: 'Compare', hint: 'head to head' },
  { to: '/lineup', label: 'Lineup', hint: 'build and score a lineup' },
  { to: '/games', label: 'Games', hint: 'models against Vegas' },
  { to: '/decide', label: 'Decide', hint: 'fourth-down value' },
  { to: '/record', label: 'Record', hint: 'track record' },
  { to: '/prospects', label: 'Prospects', hint: 'rookie comps' },
]

/** Command palette: `/` or Ctrl+K. Jumps to any screen or player. */
export function Palette({ open, onClose }: { open: boolean; onClose: () => void }) {
  const { fc } = useForecast()
  const nav = useNavigate()
  const [q, setQ] = useState('')
  const [i, setI] = useState(0)
  const input = useRef<HTMLInputElement>(null)
  useEffect(() => {
    if (open) {
      setQ('')
      setI(0)
      setTimeout(() => input.current?.focus(), 30)
    }
  }, [open])
  const items = useMemo<Item[]>(() => {
    const s = q.trim().toLowerCase()
    const out: Item[] = SCREENS.filter((x) => !s || x.label.toLowerCase().includes(s)).map((x) => ({
      key: x.to, label: x.label, hint: x.hint, go: () => nav(x.to),
    }))
    if (fc) {
      const ps = [...fc.players].sort((a, b) => b.expected - a.expected)
      const hit = s ? ps.filter((p) => p.name.toLowerCase().includes(s) || p.team.toLowerCase() === s) : ps.slice(0, 6)
      for (const p of hit.slice(0, 8)) {
        out.push({ key: uid(p), label: p.name, hint: `${p.pos} · ${p.team} · ${p.expected.toFixed(1)} pts`, color: isPosition(p.pos) ? POSITION_COLOR[p.pos] : undefined, go: () => nav(`/player/${encodeURIComponent(uid(p))}`) })
      }
    }
    return out
  }, [q, fc, nav])
  if (!open) return null
  const run = (it?: Item) => {
    if (!it) return
    it.go()
    onClose()
  }
  return (
    <div className="fixed inset-0 z-[70] flex items-start justify-center px-4 pt-[14vh]" style={{ background: 'rgb(0 0 0 / 0.55)' }} onMouseDown={onClose} role="dialog" aria-modal="true" aria-label="Command palette">
      <div className="card rise w-full max-w-lg overflow-hidden" onMouseDown={(e) => e.stopPropagation()}>
        <input
          ref={input}
          value={q}
          onChange={(e) => { setQ(e.target.value); setI(0) }}
          onKeyDown={(e) => {
            if (e.key === 'Escape') onClose()
            else if (e.key === 'ArrowDown') { e.preventDefault(); setI((x) => Math.min(items.length - 1, x + 1)) }
            else if (e.key === 'ArrowUp') { e.preventDefault(); setI((x) => Math.max(0, x - 1)) }
            else if (e.key === 'Enter') run(items[i])
          }}
          placeholder="Jump to a player or screen"
          className="mono w-full bg-transparent px-5 py-4 text-sm outline-none"
          style={{ borderBottom: '1px solid var(--pylon-hairline)' }}
        />
        <div className="max-h-[50vh] overflow-y-auto p-2" role="listbox">
          {items.map((it, k) => (
            <button
              key={it.key}
              role="option"
              aria-selected={k === i}
              onMouseEnter={() => setI(k)}
              onClick={() => run(it)}
              className="flex w-full items-center gap-3 rounded-2xl px-3 py-2.5 text-left"
              style={{ background: k === i ? 'var(--pylon-raised)' : 'transparent' }}
            >
              <span className="h-2 w-2 rounded-full" style={{ background: it.color ?? 'var(--pylon-text-dim)' }} />
              <span className="text-sm">{it.label}</span>
              <span className="mono ml-auto text-[10px]" style={{ color: 'var(--pylon-text-dim)' }}>{it.hint}</span>
            </button>
          ))}
          {items.length === 0 && <div className="mono p-4 text-xs" style={{ color: 'var(--pylon-text-dim)' }}>nothing matches</div>}
        </div>
      </div>
    </div>
  )
}
