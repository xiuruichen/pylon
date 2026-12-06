import { type ReactNode, useEffect, useRef } from 'react'
import { useSpring } from '../lib/spring'

/** Big number with a small caption. The number counts to its value with a spring. */
export function Stat({ label, value, sub, digits = 1, suffix = '', color, text }: { label: string; value: number | null; sub?: string; digits?: number; suffix?: string; color?: string; text?: string }) {
  const v = useSpring(value ?? 0)
  return (
    <div className="min-w-0" title={sub}>
      <div className="label">{label}</div>
      <div className="big mt-1 text-3xl" style={{ color }}>{text ?? (value == null ? '–' : `${v.toFixed(digits)}${suffix}`)}</div>
      {sub && <div className="mono mt-0.5 text-[10px]" style={{ color: 'var(--pylon-text-mid)' }}>{sub}</div>}
    </div>
  )
}

export const Card = ({ children, className = '', style }: { children: ReactNode; className?: string; style?: React.CSSProperties }) => (
  <section className={`card rise ${className}`} style={style}>{children}</section>
)

export const ModelNote = () => (
  <span className="mono text-[10px]" style={{ color: 'var(--pylon-text-dim)' }}>model output, not advice</span>
)

/**
 * Dots assemble into a shape: the loading state. A grid of dots whose size follows a travelling wave, drawn on a canvas so it costs
 * almost nothing; it is shown while data loads or a 3D chunk is fetched. (No generic spinner.)
 */
export function DotAssemble({ label = 'loading', height = 220 }: { label?: string; height?: number }) {
  const ref = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const c = ref.current
    if (!c) return
    const ctx = c.getContext('2d')
    if (!ctx) return
    const reduced = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches
    let raf = 0
    const draw = (t: number) => {
      const w = c.clientWidth
      const h = c.clientHeight
      const dpr = Math.min(2, window.devicePixelRatio || 1)
      if (c.width !== w * dpr) {
        c.width = w * dpr
        c.height = h * dpr
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
      ctx.clearRect(0, 0, w, h)
      const gap = 12
      const cols = Math.floor(w / gap)
      const rows = Math.floor(h / gap)
      const time = reduced ? 3 : t / 1000
      for (let i = 0; i < cols; i++) {
        const u = i / (cols - 1)
        // a bell profile that the dots rise into: the same shape every forecast has
        const bell = Math.exp(-Math.pow((u - 0.42) / 0.2, 2)) * rows * 0.8 * Math.min(1, time / 1.6)
        for (let j = 0; j < rows; j++) {
          const on = rows - j <= bell
          const pulse = 0.5 + 0.5 * Math.sin(time * 2 - i * 0.35)
          ctx.fillStyle = on ? `rgba(232,230,225,${0.35 + 0.4 * pulse})` : 'rgba(255,255,255,0.05)'
          ctx.beginPath()
          ctx.arc(8 + i * gap, 8 + j * gap, on ? 2.4 : 1.1, 0, Math.PI * 2)
          ctx.fill()
        }
      }
      if (!reduced) raf = requestAnimationFrame(draw)
    }
    raf = requestAnimationFrame(draw)
    return () => cancelAnimationFrame(raf)
  }, [])
  return (
    <div className="relative w-full" style={{ height }} role="status" aria-label={label}>
      <canvas ref={ref} className="h-full w-full" />
      <div className="label absolute bottom-2 left-3">{label}</div>
    </div>
  )
}
