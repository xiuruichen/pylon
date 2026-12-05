import { useEffect, useMemo, useRef } from 'react'
import { type Player, uid } from '../lib/data'
import { POSITION_COLOR, isPosition } from '../lib/positions'

interface Props {
  players: Player[]
  selectedId: string | null
  onSelect: (id: string) => void
  onPreview: (id: string | null) => void
  pos: string
  query: string
}

export const rankPlayers = (players: Player[], pos: string, query: string) => {
  const q = query.trim().toLowerCase()
  return players
    .filter((p) => (pos === 'ALL' || p.pos === pos) && (!q || p.name.toLowerCase().includes(q) || p.team.toLowerCase().includes(q)))
    .sort((a, b) => b.expected - a.expected)
}

// Ranked by expected points (stack x P(active)). The inline bar is the same unconditional expectation, so the list already
// shows who is a risk: the faint segment is what P(active) takes away from the stack.
export function PlayerList({ players, selectedId, onSelect, onPreview, pos, query }: Props) {
  const rows = useMemo(() => rankPlayers(players, pos, query), [players, pos, query])
  const max = useMemo(() => Math.max(...players.map((p) => p.stack), 1), [players])
  const sel = useRef<HTMLButtonElement>(null)
  useEffect(() => {
    sel.current?.scrollIntoView({ block: 'nearest' })
  }, [selectedId])
  return (
    <div role="listbox" aria-label="Players" className="flex flex-col gap-1 overflow-y-auto pr-1" onPointerLeave={() => onPreview(null)}>
      {rows.map((p, i) => {
        const on = uid(p) === selectedId
        const c = isPosition(p.pos) ? POSITION_COLOR[p.pos] : '#888'
        return (
          <button
            key={uid(p)}
            ref={on ? sel : undefined}
            role="option"
            aria-selected={on}
            onClick={() => onSelect(uid(p))}
            onPointerEnter={() => onPreview(uid(p))}
            className="grid grid-cols-[1.6rem_1fr_3.2rem] items-center gap-3 rounded-2xl px-3 py-2 text-left transition-transform active:scale-[0.985]"
            style={{ background: on ? 'var(--pylon-raised)' : 'transparent', boxShadow: on ? 'var(--pylon-edge)' : 'none' }}
          >
            <span className="mono text-[10px]" style={{ color: 'var(--pylon-text-dim)' }}>{i + 1}</span>
            <span className="min-w-0">
              <span className="flex items-center gap-2">
                <span className="h-2 w-2 shrink-0 rounded-full" style={{ background: c }} />
                <span className="truncate text-sm">{p.name}</span>
                {p.status && <span className="mono text-[9px]" style={{ color: '#ff9a6b' }}>{p.status.slice(0, 1)}</span>}
              </span>
              <span className="mt-1.5 flex h-1.5 w-full overflow-hidden rounded-full" style={{ background: 'var(--pylon-hairline)' }}>
                <span style={{ width: `${(p.expected / max) * 100}%`, background: c }} />
                <span style={{ width: `${((p.stack - p.expected) / max) * 100}%`, background: c, opacity: 0.22 }} />
              </span>
            </span>
            <span className="mono text-right text-sm tabular-nums">{p.expected.toFixed(1)}</span>
          </button>
        )
      })}
      {rows.length === 0 && <div className="mono p-4 text-xs" style={{ color: 'var(--pylon-text-dim)' }}>no players match</div>}
    </div>
  )
}
