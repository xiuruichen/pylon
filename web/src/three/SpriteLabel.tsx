import { useEffect, useMemo } from 'react'
import * as THREE from 'three'

// Text inside the scene as a canvas-textured sprite (no DOM, no extra React roots, no font download).
export function SpriteLabel({
  text,
  position,
  color = '#9a9aa2',
  height = 0.2,
}: {
  text: string
  position: [number, number, number]
  color?: string
  height?: number
}) {
  const { texture, aspect } = useMemo(() => {
    const c = document.createElement('canvas')
    const px = 48
    const ctx = c.getContext('2d')!
    ctx.font = `${px}px "Geist Mono", ui-monospace, Menlo, Consolas, monospace`
    const w = Math.ceil(ctx.measureText(text).width) + 16
    c.width = w
    c.height = px + 16
    ctx.font = `${px}px "Geist Mono", ui-monospace, Menlo, Consolas, monospace`
    ctx.fillStyle = color
    ctx.textBaseline = 'middle'
    ctx.fillText(text, 8, c.height / 2)
    const t = new THREE.CanvasTexture(c)
    t.colorSpace = THREE.SRGBColorSpace
    t.anisotropy = 4
    return { texture: t, aspect: c.width / c.height }
  }, [text, color])
  useEffect(() => () => texture.dispose(), [texture])
  return (
    <sprite position={position} scale={[height * aspect, height, 1]}>
      <spriteMaterial map={texture} transparent depthWrite={false} />
    </sprite>
  )
}
