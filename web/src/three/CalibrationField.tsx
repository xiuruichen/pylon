import { Line, OrbitControls } from '@react-three/drei'
import { Canvas } from '@react-three/fiber'
import { useMemo } from 'react'
import * as THREE from 'three'
import { type CalBin, GAP_PER_DOT } from '../lib/calibration'
import { SpriteLabel } from './SpriteLabel'

// A calibration landscape. For every predicted-probability bin a column of dots rises (observed higher than predicted) or hangs
// (observed lower) from the flat "perfectly calibrated" plane; one dot is half a percentage point. A calibrated model is a flat
// plane. The front row is the learned P(active) model, the back row is the appearance-rate baseline it is compared with.
const X_SPAN = 4.4
const ROW_Z = [0.7, -0.9]

function Row({ bins, z, color }: { bins: CalBin[]; z: number; color: string }) {
  const { pos, col } = useMemo(() => {
    const p: number[] = []
    const c: number[] = []
    const base = new THREE.Color(color)
    const warm = new THREE.Color('#ff9a6b')
    for (const b of bins) {
      const gap = b.obs - b.pred
      const n = Math.round(Math.abs(gap) / GAP_PER_DOT)
      const x = (b.pred * 2 - 1) * X_SPAN
      for (let k = 0; k < n; k++) {
        const y = (gap >= 0 ? 1 : -1) * (k + 0.5) * 0.1
        for (let w = 0; w < 4; w++) {
          p.push(x + ((w % 2) - 0.5) * 0.11, y, z + (Math.floor(w / 2) - 0.5) * 0.11)
          const col = gap >= 0 ? base : warm
          const fade = 1 - 0.55 * (k / Math.max(n, 1))
          c.push(col.r * fade, col.g * fade, col.b * fade)
        }
      }
    }
    return { pos: new Float32Array(p), col: new Float32Array(c) }
  }, [bins, z, color])
  return (
    <>
      <points frustumCulled={false}>
        <bufferGeometry>
          <bufferAttribute attach="attributes-position" args={[pos, 3]} />
          <bufferAttribute attach="attributes-color" args={[col, 3]} />
        </bufferGeometry>
        <pointsMaterial size={0.12} sizeAttenuation vertexColors transparent opacity={0.95} />
      </points>
      <Line points={[[-X_SPAN - 0.2, 0, z], [X_SPAN + 0.2, 0, z]]} color="#ffffff" transparent opacity={0.22} lineWidth={1} />
    </>
  )
}

export function CalibrationField({ model, rate }: { model: CalBin[]; rate: CalBin[] }) {
  return (
    <Canvas camera={{ position: [-1.6, 3.4, 7.2], fov: 32 }} dpr={[1, 2]} gl={{ antialias: true, alpha: true }}>
      <group position={[0, 0.2, 0]}>
        <Row bins={model} z={ROW_Z[0]} color="#2ee6c2" />
        <Row bins={rate} z={ROW_Z[1]} color="#9a9aa8" />
        <SpriteLabel text="learned P(active)" position={[-X_SPAN + 0.8, 0.28, ROW_Z[0] + 0.25]} height={0.2} color="#2ee6c2" />
        <SpriteLabel text="appearance rate" position={[-X_SPAN + 0.8, 0.28, ROW_Z[1] - 0.25]} height={0.2} color="#9a9aa8" />
        <SpriteLabel text="low chance to play" position={[-X_SPAN + 0.6, -0.1, ROW_Z[0] + 0.9]} height={0.18} />
        <SpriteLabel text="high" position={[X_SPAN - 0.1, -0.1, ROW_Z[0] + 0.9]} height={0.18} />
        <SpriteLabel text="flat = calibrated" position={[X_SPAN - 0.8, 0.28, ROW_Z[1] - 0.25]} height={0.18} />
      </group>
      <OrbitControls enablePan={false} enableZoom={false} enableDamping dampingFactor={0.08} target={[0, 0, 0]} minPolarAngle={0.9} maxPolarAngle={1.6} minAzimuthAngle={-0.8} maxAzimuthAngle={0.8} />
    </Canvas>
  )
}
