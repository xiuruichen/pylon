import { Line, OrbitControls } from '@react-three/drei'
import { Canvas, useFrame } from '@react-three/fiber'
import { useMemo, useRef } from 'react'
import * as THREE from 'three'
import type { Decisions } from '../lib/data'
import { ACTION_COLOR, bestAction, bestValue } from '../lib/decide'
import { SpriteLabel } from './SpriteLabel'

// The value surface: one dot per (yards to go, distance to the end zone). Height is the expected net points of the best fourth-down
// choice there, colour is which choice it is. The selected situation is a bright marker on the surface, so moving a slider moves
// a visible point across the terrain. Nothing here is decoration: the shape IS the decision table.
const X_SPAN = 4.2
const Z_SPAN = 1.55
const H_SCALE = 0.62
const xOf = (yl: number) => ((50 - yl) / 49) * X_SPAN
const zOf = (ytg: number) => ((ytg - 10.5) / 9.5) * Z_SPAN
const yOf = (v: number) => v * H_SCALE

function Surface({ T, ytg, yl }: { T: Decisions; ytg: number; yl: number }) {
  const { pos, col } = useMemo(() => {
    const n = T.ytg.length * T.yl.length
    const pos = new Float32Array(n * 3)
    const col = new Float32Array(n * 3)
    let i = 0
    for (let a = 0; a < T.ytg.length; a++)
      for (let b = 0; b < T.yl.length; b++) {
        const q = T.q[a][b]
        const k = bestAction(q)
        const v = bestValue(q)
        pos.set([xOf(T.yl[b]), yOf(v), zOf(T.ytg[a])], i * 3)
        const c = new THREE.Color(ACTION_COLOR[k])
        const depth = 0.55 + 0.45 * ((v + 2) / 6)
        col.set([c.r * depth, c.g * depth, c.b * depth], i * 3)
        i++
      }
    return { pos, col }
  }, [T])
  const q = T.q[ytg - 1][yl - 1]
  const v = bestValue(q)
  const marker = useRef<THREE.Mesh>(null)
  const target = useMemo(() => new THREE.Vector3(), [])
  useFrame((_, dt) => {
    // the marker glides to the chosen situation like a physical weight, not a teleport
    target.set(xOf(yl), yOf(v), zOf(ytg))
    marker.current?.position.lerp(target, 1 - Math.exp(-dt * 14))
  })
  return (
    <>
      <points frustumCulled={false}>
        <bufferGeometry>
          <bufferAttribute attach="attributes-position" args={[pos, 3]} />
          <bufferAttribute attach="attributes-color" args={[col, 3]} />
        </bufferGeometry>
        <pointsMaterial size={0.085} sizeAttenuation vertexColors transparent opacity={0.95} />
      </points>
      {/* field floor: yard markers every 10, and the zero-points plane edge */}
      {Array.from({ length: 11 }, (_, k) => 100 - k * 10).filter((y) => y >= 1 && y <= 99).map((y) => (
        <Line key={y} points={[[xOf(y), 0, -Z_SPAN - 0.15], [xOf(y), 0, Z_SPAN + 0.15]]} color="#ffffff" transparent opacity={0.1} lineWidth={1} />
      ))}
      <Line points={[[-X_SPAN - 0.1, 0, Z_SPAN + 0.15], [X_SPAN + 0.1, 0, Z_SPAN + 0.15]]} color="#ffffff" transparent opacity={0.18} lineWidth={1} />
      <SpriteLabel text="own goal line" position={[-X_SPAN, -0.25, Z_SPAN + 0.3]} height={0.2} />
      <SpriteLabel text="opponent end zone" position={[X_SPAN - 0.2, -0.25, Z_SPAN + 0.3]} height={0.2} />
      <SpriteLabel text="1 yard to go" position={[X_SPAN + 0.3, 0, -Z_SPAN]} height={0.18} />
      <SpriteLabel text="20 yards" position={[X_SPAN + 0.3, 0, Z_SPAN]} height={0.18} />
      <mesh ref={marker}>
        <sphereGeometry args={[0.12, 20, 20]} />
        <meshBasicMaterial color="#ffffff" />
      </mesh>
    </>
  )
}

export function ValueSurface({ T, ytg, yl }: { T: Decisions; ytg: number; yl: number }) {
  return (
    <Canvas camera={{ position: [-1.6, 3.2, 6.9], fov: 36 }} dpr={[1, 2]} gl={{ antialias: true, alpha: true }}>
      <group position={[0, -0.5, 0]}>
        <Surface T={T} ytg={ytg} yl={yl} />
      </group>
      <OrbitControls enablePan={false} enableZoom={false} enableDamping dampingFactor={0.08} target={[0, 0.5, 0]} minPolarAngle={0.7} maxPolarAngle={1.45} minAzimuthAngle={-1.1} maxAzimuthAngle={0.9} />
    </Canvas>
  )
}
