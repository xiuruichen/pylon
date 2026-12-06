import { useEffect, useRef, useState } from 'react'

/**
 * Damped spring chasing `target`. Used for counting numbers and for any value that should move like a physical thing.
 * stiffness/damping are tuned for a small overshoot; with reduced motion the value jumps.
 */
export function useSpring(target: number, stiffness = 170, damping = 17): number {
  const [v, setV] = useState(target)
  const state = useRef({ x: target, v: 0, t: target })
  state.current.t = target
  useEffect(() => {
    if (window.matchMedia?.('(prefers-reduced-motion: reduce)').matches) {
      state.current.x = target
      setV(target)
      return
    }
    let raf = 0
    let last = performance.now()
    const step = (now: number) => {
      const s = state.current
      const dt = Math.min(0.032, (now - last) / 1000)
      last = now
      const a = -stiffness * (s.x - s.t) - damping * s.v
      s.v += a * dt
      s.x += s.v * dt
      if (Math.abs(s.x - s.t) < 0.001 && Math.abs(s.v) < 0.001) {
        s.x = s.t
        setV(s.x)
        return
      }
      setV(s.x)
      raf = requestAnimationFrame(step)
    }
    raf = requestAnimationFrame(step)
    return () => cancelAnimationFrame(raf)
  }, [target, stiffness, damping])
  return v
}
