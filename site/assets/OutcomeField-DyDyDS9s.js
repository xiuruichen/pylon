import{a as e,i as t,l as n,n as r,o as i,r as a,s as o,t as s}from"./SpriteLabel-BcNn6MNH.js";import{C as c,b as l,d as u,o as d,s as f}from"./index-B9cuBzxF.js";var p=c(l(),1),m=u(),h=25,g=36,_=4,v=.43,y=.55,b=.115,x=.11,S=-5.4350000000000005,C=.105,w=`
  attribute vec3 aIdx;               // col, row, layer
  uniform float uH[${h}];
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
    float x = ${S.toFixed(4)} + col * ${v} + (col > 0.5 ? ${y} : 0.0);
    vec3 p = vec3(x, row * ${b}, (layer - ${1.5.toFixed(1)}) * ${x});
    // the column under the pointer swells toward the camera: it is the column being read
    float near = exp(-pow((x - uPtr) / ${(v*1.6).toFixed(3)}, 2.0));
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
`,T=`
  varying vec3 vColor; varying float vA;
  void main() {
    if (vA < 0.02) discard;
    vec2 c = gl_PointCoord - 0.5;
    float r = dot(c, c);
    if (r > 0.25) discard;
    gl_FragColor = vec4(vColor * (1.0 - 0.45 * r * 4.0), 1.0);
  }
`,E=(e,t)=>-4.670000000000001+e/t*24*v;function D({dist:t,accent:r,band:c,stack:l,consensus:u,threshold:y,onThreshold:b}){let x=(0,p.useRef)(null),D=(0,p.useRef)(new Float32Array(h)),O=(0,p.useRef)(1e3),k=(0,p.useMemo)(()=>f(t,g),[t]),A=(0,p.useMemo)(()=>{let e=new Float32Array(900*_*3),t=0;for(let n=0;n<h;n++)for(let r=0;r<g;r++)for(let i=0;i<_;i++)e.set([n,r,i],3*t++);return e},[]),j=(0,p.useMemo)(()=>new Float32Array(A.length),[A]),M=(0,p.useMemo)(()=>({uH:{value:Array.from({length:h},()=>0)},uBin:{value:1},uT:{value:-1},uBand:{value:new n},uBand90:{value:new o},uAccent:{value:new i},uPx:{value:17},uPtr:{value:1e3}}),[]);(0,p.useEffect)(()=>{M.uAccent.value.set(r)},[r,M]),e((e,n)=>{let r=x.current.uniforms,i=e.camera;r.uPx.value=C*e.size.height*e.viewport.dpr/(2*Math.tan(i.fov*Math.PI/360));let a=1-Math.exp(-n*7);for(let e=0;e<h;e++)D.current[e]+=(k[e]-D.current[e])*a,r.uH.value[e]=D.current[e];let o=O.current;r.uPtr.value=Math.abs(r.uPtr.value)>500||o>500?o:r.uPtr.value+(o-r.uPtr.value)*(1-Math.exp(-n*16)),r.uBin.value=d(t),r.uT.value=y??-1,r.uBand.value.set(c.lo50,c.hi50,c.lo80,c.hi80),r.uBand90.value.set(c.lo90,c.hi90)});let N=e=>{O.current=e.point.x;let n=(e.point.x- -4.670000000000001)/(24*v)*t.histMax;b(Math.max(0,Math.min(t.histMax,Math.round(n*2)/2)))},P=(0,p.useMemo)(()=>{let e=t.histMax>25?10:5,n=[];for(let r=0;r<=t.histMax;r+=e)n.push(r);return n},[t.histMax]),F=e=>E(e,t.histMax),I=4.340000000000001;return(0,m.jsxs)(m.Fragment,{children:[(0,m.jsxs)(`points`,{frustumCulled:!1,children:[(0,m.jsxs)(`bufferGeometry`,{children:[(0,m.jsx)(`bufferAttribute`,{attach:`attributes-position`,args:[j,3]}),(0,m.jsx)(`bufferAttribute`,{attach:`attributes-aIdx`,args:[A,3]})]}),(0,m.jsx)(`shaderMaterial`,{ref:x,vertexShader:w,fragmentShader:T,uniforms:M})]}),(0,m.jsx)(a,{points:[[F(l),0,0],[F(l),I,0]],color:`#f4f1ea`,lineWidth:1.2,dashed:!0,dashSize:.08,gapSize:.08}),u!=null&&(0,m.jsx)(a,{points:[[F(u),0,0],[F(u),I*.8,0]],color:`#ffc857`,lineWidth:1.2,dashed:!0,dashSize:.05,gapSize:.1}),y!=null&&y>0&&(0,m.jsx)(a,{points:[[F(y),0,0],[F(y),I,0]],color:r,lineWidth:2}),(0,m.jsx)(s,{text:`stack ${l.toFixed(1)}`,position:[F(l),4.5200000000000005,0],color:`#f4f1ea`,height:.21}),u!=null&&(0,m.jsx)(s,{text:`consensus ${u.toFixed(1)}`,position:[F(u),3.652000000000001,0],color:`#ffc857`,height:.21}),(0,m.jsx)(s,{text:`out`,position:[S,-.3,0]}),P.map(e=>(0,m.jsx)(s,{text:String(e),position:[F(e),-.3,0]},e)),(0,m.jsxs)(`mesh`,{position:[0,I/2,.3],onPointerMove:N,onPointerOut:()=>{O.current=1e3,b(null)},children:[(0,m.jsx)(`planeGeometry`,{args:[12.16,5.340000000000001]}),(0,m.jsx)(`meshBasicMaterial`,{transparent:!0,opacity:0,depthWrite:!1})]})]})}function O(e){return(0,m.jsxs)(t,{camera:{position:[0,2.3,9.6],fov:36},dpr:[1,2],gl:{antialias:!0,alpha:!0},children:[(0,m.jsx)(`group`,{position:[0,-.6,0],children:(0,m.jsx)(D,{...e})}),(0,m.jsx)(r,{enablePan:!1,enableZoom:!1,enableDamping:!0,dampingFactor:.08,target:[0,1.7,0],minAzimuthAngle:-.55,maxAzimuthAngle:.55,minPolarAngle:1.1,maxPolarAngle:1.62})]})}export{O as OutcomeField};