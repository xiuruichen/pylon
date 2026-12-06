import { useEffect, useState } from 'react'

// What this device can do. 3D scenes load only when `rich` is true; otherwise every scene has a flat SVG twin with the same data.
function webglOk(): boolean {
  try {
    const c = document.createElement('canvas')
    return !!(c.getContext('webgl2') ?? c.getContext('webgl'))
  } catch {
    return false
  }
}

export interface Capability {
  webgl: boolean
  reducedMotion: boolean
  lowPower: boolean
  /** true when the 3D version should be shown */
  rich: boolean
}

export function detect(): Capability {
  const nav = navigator as Navigator & { deviceMemory?: number }
  const reducedMotion = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches ?? false
  const lowPower = (nav.deviceMemory ?? 8) < 4 || (navigator.hardwareConcurrency ?? 8) < 4
  const webgl = webglOk()
  const forced = new URLSearchParams(location.hash.split('?')[1] ?? location.search).get('3d')
  const rich = forced === '0' ? false : forced === '1' ? webgl : webgl && !reducedMotion && !lowPower
  return { webgl, reducedMotion, lowPower, rich }
}

export function useCapability(): Capability {
  const [cap, setCap] = useState<Capability>(detect)
  useEffect(() => {
    const mq = window.matchMedia?.('(prefers-reduced-motion: reduce)')
    if (!mq) return
    const on = () => setCap(detect())
    mq.addEventListener('change', on)
    return () => mq.removeEventListener('change', on)
  }, [])
  return cap
}

/** A short physical tap on phones that support it. No-op elsewhere and when the user prefers reduced motion. */
export function haptic(ms = 8) {
  if (typeof navigator === 'undefined' || !('vibrate' in navigator)) return
  if (window.matchMedia?.('(prefers-reduced-motion: reduce)').matches) return
  try {
    navigator.vibrate(ms)
  } catch {
    /* some browsers throw without a recent user gesture */
  }
}
