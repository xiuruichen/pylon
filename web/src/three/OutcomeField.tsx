import { Line, OrbitControls } from '@react-three/drei'
import { Canvas, type ThreeEvent, useFrame } from '@react-three/fiber'
import { useEffect, useMemo, useRef } from 'react'
import * as THREE from 'three'
import { type Dist, binWidth, columnHeights } from '../lib/dist'
import { SpriteLabel } from './SpriteLabel'

// The Outcome Field: one column of dots per outcome bin, height = probability (unconditional). The leftmost, separated column is
// the probability the player does not play (exactly 0 points). Brightness encodes the conformal bands (50/80/90%); dots below the
// pointer's threshold dim so the bright mass IS "chance of reaching X". All of it is the real forecast.
const N_COL = 25 // 1 spike + 24 bins
const ROWS = 36
const LAYERS = 4
const DX = 0.43
const GAP = 0.55 // extra space after the spike column
const DY = 0.115
const DZ = 0.11
const X0 = -((N_COL - 1) * DX + GAP) / 2
const DOT_WORLD = 0.105 // dot diameter in world units (row pitch is 0.115, so a full column reads as a solid, textured bar)

const vertex = /* glsl */ `
  attribute vec3 aIdx;               // col, row, layer
  uniform float uH[${N_COL}];
  uniform float uBin;                // points per bin
  uniform float uT;                  // threshold in points, < 0 = none
  uniform vec4 uBand;                // lo50 hi50 lo80 hi80
  uniform vec2 uBand90;              // lo90 hi90
  uniform vec3 uAccent;
  uniform float uPx;
  uniform float uPtr;                // pointer x in world units (1e3 = none)
  varying vec3 vColor;
  varying float vA;
  void main() {
    float col = aIdx.x, row = aIdx.y, layer = aIdx.z;
    int ci = int(col + 0.5);
    float h = uH[ci];
    float vis = clamp(h - row, 0.0, 1.0);
    float x = ${X0.toFixed(4)} + col * ${DX} + (col > 0.5 ? ${GAP} : 0.0);
    vec3 p = vec3(x, row * ${DY}, (layer - ${((LAYERS - 1) / 2).toFixed(1)}) * ${DZ});
    // the column under the pointer swells toward the camera: it is the column being read
    float near = exp(-pow((x - uPtr) / ${(DX * 1.6).toFixed(3)}, 2.0));
    p.z += near * 0.45;
    float v = col < 0.5 ? 0.0 : (col - 0.5) * uBin;
    // band class by this column's value: 0 inside 50%, 1 inside 80%, 2 inside 90%, 3 outside
    float k = (v >= uBand.x && v <= uBand.y) ? 0.0 : (v >= uBand.z && v <= uBand.w) ? 1.0 : (v >= uBand90.x && v <= uBand90.y) ? 2.0 : 3.0;
    float lum = k < 0.5 ? 1.0 : k < 1.5 ? 0.66 : k < 2.5 ? 0.42 : 0.22;
    vec3 c = col < 0.5 ? vec3(0.62, 0.64, 0.7) * 0.75 : uAccent * lum;
    float below = (uT >= 0.0 && v < uT - 1e-4) ? 1.0 : 0.0;
    if (uT >= 0.0 && col < 0.5 && uT > 0.0) below = 1.0;
    c *= mix(1.0, 0.2, below);
    c += near * 0.25;
    vColor = c;
    vA = vis;
    vec4 mv = modelViewMatrix * vec4(p, 1.0);
    gl_PointSize = uPx * (0.35 + 0.65 * vis) * (1.0 + 0.45 * near) / -mv.z;   // uPx = world dot diameter * (pixels per world unit at distance 1)
    gl_Position = projectionMatrix * mv;
  }
`
const fragment = /* glsl */ `
  varying vec3 vColor; varying float vA;
  void main() {
    if (vA < 0.02) discard;
    vec2 c = gl_PointCoord - 0.5;
    float r = dot(c, c);
    if (r > 0.25) discard;
    gl_FragColor = vec4(vColor * (1.0 - 0.45 * r * 4.0), 1.0);
  }
`

export interface FieldProps {
  dist: Dist
  accent: string
  band: { lo50: number; hi50: number; lo80: number; hi80: number; lo90: number; hi90: number }
  stack: number
  consensus: number | null
  threshold: number | null
  onThreshold: (t: number | null) => void
}

// bin k (1-based) is centred on value (k - 0.5) * histMax / 24 and sits at x = X0 + GAP + k * DX; this is that map's continuous form
const valueToX = (v: number, histMax: number) => X0 + GAP + 0.5 * DX + (v / histMax) * (N_COL - 1) * DX

function Field({ dist, accent, band, stack, consensus, threshold, onThreshold }: FieldProps) {
  const mat = useRef<THREE.ShaderMaterial>(null)
  const heights = useRef(new Float32Array(N_COL))
  const ptr = useRef(1000)
  const target = useMemo(() => columnHeights(dist, ROWS), [dist])
  const idx = useMemo(() => {
    const a = new Float32Array(N_COL * ROWS * LAYERS * 3)
    let i = 0
    for (let c = 0; c < N_COL; c++) for (let r = 0; r < ROWS; r++) for (let l = 0; l < LAYERS; l++) a.set([c, r, l], 3 * i++)
    return a
  }, [])
  const pos = useMemo(() => new Float32Array(idx.length), [idx])
  const uniforms = useMemo(
    () => ({
      uH: { value: Array.from({ length: N_COL }, () => 0) },
      uBin: { value: 1 },
      uT: { value: -1 },
      uBand: { value: new THREE.Vector4() },
      uBand90: { value: new THREE.Vector2() },
      uAccent: { value: new THREE.Color() },
      uPx: { value: 17 },
      uPtr: { value: 1000 },
    }),
    [],
  )
  useEffect(() => {
    uniforms.uAccent.value.set(accent)
  }, [accent, uniforms])

  useFrame((state, dt) => {
    const u = mat.current!.uniforms
    const cam = state.camera as THREE.PerspectiveCamera
    // pixels per world unit at distance 1 for this canvas, so a dot is DOT_WORLD wide in the scene whatever the screen size
    u.uPx.value = (DOT_WORLD * state.size.height * state.viewport.dpr) / (2 * Math.tan((cam.fov * Math.PI) / 360))
    const k = 1 - Math.exp(-dt * 7) // critically damped chase: columns rise and settle when the player changes
    for (let i = 0; i < N_COL; i++) {
      heights.current[i] += (target[i] - heights.current[i]) * k
      u.uH.value[i] = heights.current[i]
    }
    // smoothed pointer: eases toward the cursor when it is over the field, and slides away when it leaves
    const tp = ptr.current
    u.uPtr.value = Math.abs(u.uPtr.value) > 500 || tp > 500 ? tp : u.uPtr.value + (tp - u.uPtr.value) * (1 - Math.exp(-dt * 16))
    u.uBin.value = binWidth(dist)
    u.uT.value = threshold ?? -1
    u.uBand.value.set(band.lo50, band.hi50, band.lo80, band.hi80)
    u.uBand90.value.set(band.lo90, band.hi90)
  })

  const move = (e: ThreeEvent<PointerEvent>) => {
    ptr.current = e.point.x
    const t = ((e.point.x - (X0 + GAP + 0.5 * DX)) / ((N_COL - 1) * DX)) * dist.histMax
    onThreshold(Math.max(0, Math.min(dist.histMax, Math.round(t * 2) / 2)))
  }
  const ticks = useMemo(() => {
    const step = dist.histMax > 25 ? 10 : 5
    const out: number[] = []
    for (let v = 0; v <= dist.histMax; v += step) out.push(v)
    return out
  }, [dist.histMax])
  const xAt = (v: number) => valueToX(v, dist.histMax)
  const top = ROWS * DY + 0.2

  return (
    <>
      <points frustumCulled={false}>
        <bufferGeometry>
          <bufferAttribute attach="attributes-position" args={[pos, 3]} />
          <bufferAttribute attach="attributes-aIdx" args={[idx, 3]} />
        </bufferGeometry>
        <shaderMaterial ref={mat} vertexShader={vertex} fragmentShader={fragment} uniforms={uniforms} />
      </points>

      {/* markers: where the model's point forecast and the consensus sit on the same axis */}
      <Line points={[[xAt(stack), 0, 0], [xAt(stack), top, 0]]} color="#f4f1ea" lineWidth={1.2} dashed dashSize={0.08} gapSize={0.08} />
      {consensus != null && (
        <Line points={[[xAt(consensus), 0, 0], [xAt(consensus), top * 0.8, 0]]} color="#ffc857" lineWidth={1.2} dashed dashSize={0.05} gapSize={0.1} />
      )}
      {threshold != null && threshold > 0 && <Line points={[[xAt(threshold), 0, 0], [xAt(threshold), top, 0]]} color={accent} lineWidth={2} />}

      <SpriteLabel text={`stack ${stack.toFixed(1)}`} position={[xAt(stack), top + 0.18, 0]} color="#f4f1ea" height={0.21} />
      {consensus != null && (
        <SpriteLabel text={`consensus ${consensus.toFixed(1)}`} position={[xAt(consensus), top * 0.8 + 0.18, 0]} color="#ffc857" height={0.21} />
      )}
      <SpriteLabel text="out" position={[X0, -0.3, 0]} />
      {ticks.map((v) => (
        <SpriteLabel key={v} text={String(v)} position={[xAt(v), -0.3, 0]} />
      ))}

      {/* invisible plane that turns the pointer position into a points threshold */}
      <mesh position={[0, top / 2, 0.3]} onPointerMove={move} onPointerOut={() => {
          ptr.current = 1000
          onThreshold(null)
        }}>
        <planeGeometry args={[(N_COL + 2) * DX + GAP, top + 1]} />
        <meshBasicMaterial transparent opacity={0} depthWrite={false} />
      </mesh>
    </>
  )
}

export function OutcomeField(props: FieldProps) {
  return (
    <Canvas camera={{ position: [0, 2.3, 9.6], fov: 36 }} dpr={[1, 2]} gl={{ antialias: true, alpha: true }}>
      <group position={[0, -0.6, 0]}>
        <Field {...props} />
      </group>
      <OrbitControls
        enablePan={false}
        enableZoom={false}
        enableDamping
        dampingFactor={0.08}
        target={[0, 1.7, 0]}
        minAzimuthAngle={-0.55}
        maxAzimuthAngle={0.55}
        minPolarAngle={1.1}
        maxPolarAngle={1.62}
      />
    </Canvas>
  )
}
