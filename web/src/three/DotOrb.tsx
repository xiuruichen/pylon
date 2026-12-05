import { Canvas, useFrame } from '@react-three/fiber'
import { useMemo, useRef } from 'react'
import * as THREE from 'three'

// Material proof for the Pylon look: a sphere built from dots whose size is the lighting (halftone),
// that "dithers in" on load and tilts toward the cursor. Instanced as one Points draw call.
const vertex = /* glsl */ `
  uniform float uTime; uniform float uIn; uniform vec3 uLight; uniform float uPx;
  attribute float aSeed;
  varying float vLit;
  void main() {
    vec3 n = normalize(position);
    float lit = clamp(dot(n, normalize(uLight)) * 0.5 + 0.5, 0.0, 1.0);
    // dither-in: each dot appears when the global ramp passes its own random threshold
    float on = step(aSeed, uIn);
    vLit = lit * on;
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    gl_PointSize = uPx * (0.2 + 1.3 * lit) * on / -mv.z;
    gl_Position = projectionMatrix * mv;
  }
`
const fragment = /* glsl */ `
  uniform vec3 uColor;
  varying float vLit;
  void main() {
    vec2 c = gl_PointCoord - 0.5;
    if (dot(c, c) > 0.25) discard;
    gl_FragColor = vec4(uColor * (0.35 + 0.9 * vLit), 1.0);
  }
`

function Orb({ color = '#2ee6c2', count = 9000 }: { color?: string; count?: number }) {
  const mat = useRef<THREE.ShaderMaterial>(null)
  const group = useRef<THREE.Group>(null)
  const { positions, seeds } = useMemo(() => {
    const p = new Float32Array(count * 3)
    const s = new Float32Array(count)
    const golden = Math.PI * (3 - Math.sqrt(5))
    for (let i = 0; i < count; i++) {
      const y = 1 - (i / (count - 1)) * 2
      const r = Math.sqrt(1 - y * y)
      const t = golden * i
      p.set([Math.cos(t) * r, y, Math.sin(t) * r], i * 3)
      s[i] = Math.random()
    }
    return { positions: p, seeds: s }
  }, [count])
  const uniforms = useMemo(
    () => ({
      uTime: { value: 0 },
      uIn: { value: 0 },
      uLight: { value: new THREE.Vector3(0.6, 0.7, 1) },
      uPx: { value: 9 },
      uColor: { value: new THREE.Color(color) },
    }),
    [color],
  )
  useFrame((state, dt) => {
    const u = mat.current!.uniforms
    u.uTime.value += dt
    u.uIn.value = Math.min(1, u.uIn.value + dt * 0.7)
    u.uLight.value.lerp(new THREE.Vector3(state.pointer.x * 1.4, state.pointer.y * 1.4, 1), 0.08)
    group.current!.rotation.y += dt * 0.12
    group.current!.rotation.x += (state.pointer.y * 0.25 - group.current!.rotation.x) * 0.05
  })
  return (
    <group ref={group}>
      <points>
        <bufferGeometry>
          <bufferAttribute attach="attributes-position" args={[positions, 3]} />
          <bufferAttribute attach="attributes-aSeed" args={[seeds, 1]} />
        </bufferGeometry>
        <shaderMaterial ref={mat} vertexShader={vertex} fragmentShader={fragment} uniforms={uniforms} transparent={false} />
      </points>
    </group>
  )
}

export function DotOrb({ color }: { color?: string }) {
  return (
    <Canvas camera={{ position: [0, 0, 4.2], fov: 40 }} dpr={[1, 2]} gl={{ antialias: true, alpha: true }}>
      <Orb color={color} />
    </Canvas>
  )
}
