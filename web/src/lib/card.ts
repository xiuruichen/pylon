import type { Player } from './data'
import { columnHeights } from './dist'
import { POSITION_COLOR, isPosition } from './positions'

/**
 * Draw a shareable PNG card for one player on a plain 2D canvas (never reads back WebGL, so it works on every device).
 * Same numbers as the screen: stack, expected, P(active), the 50/90% ranges, and the dot-matrix distribution.
 */
export function playerCard(p: Player, label: string, replay = false): HTMLCanvasElement {
  const W = 1200
  const H = 630
  const c = document.createElement('canvas')
  c.width = W
  c.height = H
  const g = c.getContext('2d')!
  const accent = isPosition(p.pos) ? POSITION_COLOR[p.pos] : '#888'
  g.fillStyle = '#0b0b0c'
  g.fillRect(0, 0, W, H)
  g.fillStyle = '#1a1a1c'
  g.beginPath()
  g.roundRect(24, 24, W - 48, H - 48, 36)
  g.fill()
  const txt = (s: string, x: number, y: number, size: number, color = '#e8e6e1', weight = '300', align: CanvasTextAlign = 'left') => {
    g.font = `${weight} ${size}px ui-sans-serif, system-ui, sans-serif`
    g.fillStyle = color
    g.textAlign = align
    g.fillText(s, x, y)
  }
  txt(p.name, 64, 104, 54)
  txt(`${p.pos} · ${p.team}${p.opp ? ` vs ${p.opp}` : ''} · ${label}`, 64, 140, 22, 'rgba(232,230,225,0.6)')
  const b = p.band ?? {}
  const stats: [string, string][] = [
    ['STACK (IF ACTIVE)', p.stack.toFixed(1)],
    ['EXPECTED', p.expected.toFixed(1)],
    ['P(ACTIVE)', `${Math.round(p.p_active * 100)}%`],
    ['90% RANGE', b.lo90 != null && b.hi90 != null ? `${b.lo90.toFixed(0)}–${b.hi90.toFixed(0)}` : '–'],
  ]
  stats.forEach(([k, v], i) => {
    txt(k, 64 + i * 270, 200, 15, 'rgba(232,230,225,0.4)', '400')
    txt(v, 64 + i * 270, 258, 50)
  })
  const heights = columnHeights({ hist: p.hist, histMax: p.hist_max, pActive: p.p_active }, 12)
  const n = heights.length
  const dx = (W - 128) / n
  for (let col = 0; col < n; col++) {
    const v = col === 0 ? 0 : (col - 0.5) * (p.hist_max / p.hist.length)
    const lum = col === 0 ? 0.5 : b.lo50 != null && v >= b.lo50 && v <= (b.hi50 ?? 0) ? 1 : b.lo80 != null && v >= b.lo80 && v <= (b.hi80 ?? 0) ? 0.66 : b.lo90 != null && v >= b.lo90 && v <= (b.hi90 ?? 0) ? 0.42 : 0.22
    for (let k = 0; k < 12; k++) {
      const vis = Math.max(0, Math.min(1, heights[col] - k))
      if (vis < 0.05) break
      g.globalAlpha = lum
      g.fillStyle = col === 0 ? '#9fa3ad' : accent
      g.beginPath()
      g.arc(64 + dx * (col + 0.5), 540 - k * 17, 6.4 * (0.45 + 0.55 * vis), 0, Math.PI * 2)
      g.fill()
    }
  }
  g.globalAlpha = 1
  // a replay is the live code run on a past week with the future hidden: it is not a pre-registered forecast
  txt(`PYLON · ${replay ? 'replay of a past week, future hidden' : 'forecast archived before kickoff'} · model output, not advice`, 64, 588, 15, 'rgba(232,230,225,0.4)', '400')
  txt('xiuruichen.github.io/pylon', W - 64, 588, 15, 'rgba(232,230,225,0.4)', '400', 'right')
  return c
}

export function downloadCanvas(c: HTMLCanvasElement, name: string) {
  c.toBlob((blob) => {
    if (!blob) return
    const a = document.createElement('a')
    a.href = URL.createObjectURL(blob)
    a.download = name
    a.click()
    setTimeout(() => URL.revokeObjectURL(a.href), 2000)
  }, 'image/png')
}
