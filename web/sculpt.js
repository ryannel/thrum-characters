import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

const BASE_URL = '/sculpt-inspector';

const els = {
  characterNav: document.getElementById('characterNav'),
  sculptKindBadge: document.getElementById('sculptKindBadge'),
  sculptSelect: document.getElementById('sculptSelect'),
  backToMainBtn: document.getElementById('backToMainBtn'),
  viewNav: document.getElementById('viewNav'),
  focusLabel: document.getElementById('focusLabel'),
  stageGroup: document.getElementById('stageGroup'),
  stageSelect: document.getElementById('stageSelect'),
  prevStepBtn: document.getElementById('prevStepBtn'),
  nextStepBtn: document.getElementById('nextStepBtn'),
  stageBlend: document.getElementById('stageBlend'),
  stageBlendOut: document.getElementById('stageBlendOut'),
  autoAngleToggle: document.getElementById('autoAngleToggle'),
  refChannelTabs: document.getElementById('refChannelTabs'),
  refViewport: document.getElementById('refViewport'),
  refImage: document.getElementById('refImage'),
  refZoomHint: document.getElementById('refZoomHint'),
  refEmpty: document.getElementById('refEmpty'),
  refSourceTag: document.getElementById('refSourceTag'),
  refCaption: document.getElementById('refCaption'),
  sculptModeTabs: document.getElementById('sculptModeTabs'),
  glModeBadge: document.getElementById('glModeBadge'),
  glContainer: document.getElementById('glContainer'),
  glCanvas: document.getElementById('glCanvas'),
  glStatus: document.getElementById('glStatus'),
  errorLegend: document.getElementById('errorLegend'),
  deltaLegend: document.getElementById('deltaLegend'),
  lockLegend: document.getElementById('lockLegend'),
  snapCamBtn: document.getElementById('snapCamBtn'),
  resetViewBtn: document.getElementById('resetViewBtn'),
  syncToggle: document.getElementById('syncToggle'),
  regionFocusBtns: document.getElementById('regionFocusBtns'),
  wireToggle: document.getElementById('wireToggle'),
  l2ToggleWrap: document.getElementById('l2ToggleWrap'),
  l2Toggle: document.getElementById('l2Toggle'),
  gtToggleWrap: document.getElementById('gtToggleWrap'),
  gtToggle: document.getElementById('gtToggle'),
  lightAngle: document.getElementById('lightAngle'),
  overallStatus: document.getElementById('overallStatus'),
  openSheetsBtn: document.getElementById('openSheetsBtn'),
  sheetModal: document.getElementById('sheetModal'),
  sheetTabs: document.getElementById('sheetTabs'),
  sheetModalImg: document.getElementById('sheetModalImg'),
  closeSheetBtn: document.getElementById('closeSheetBtn'),
  diagBody: document.getElementById('diagBody'),
};

const state = {
  characters: [],
  character: null,
  sculptEntry: null,
  isExperiment: false,
  manifest: null,
  subjectId: null,
  viewIdx: 0,
  refChannel: 'photo',
  sculptMode: 'clay', // clay | gloss | error | normal | depth | delta | lock
  activeSheetTab: 'plate',
  texCache: new Map(),
  errorLoadSeq: 0,
  stageIdx: 0,
  stageBlend: 1.0,
  autoFollowAngle: true,
  wireframe: false,
  useL2: false,
  showGt: false,
  sculptRoot: null,
  sculptMeshes: [],
  origLockColors: new Map(), // mesh.uuid -> Float32Array (saved COLOR_0 from GLB)
  baseMorphData: new Map(),  // mesh.uuid -> { basePos, targets: Map<key, Float32Array>, relative }
  stepGlbCache: new Map(),   // glbPath -> Promise<Array<{ pos, norm }>>
  stepLoadSeq: 0,
  gtRoot: null,
  morphKeys: [],
  bbox: { minY: 0, maxY: 1.71, cx: 0, cz: 0 },
  // Shared 2D <-> 3D synced framing state in normalized reference image coords:
  // (panU, panV) = (0, 0) is reference center; u in [-0.5, 0.5] across width, v in [-0.5, 0.5] up height.
  syncEnabled: true,
  zoom: 1.0,
  panU: 0.0,
  panV: 0.0,
  // Independent 2D state used when syncEnabled=false OR when viewing multi-panel collages (plate / detail_audit)
  ref2d: { zoom: 1.0, panU: 0.0, panV: 0.0 },
  // Saved reference camera basis for exact 1:1 2D <-> 3D projection
  camRef: null,
  isApplyingSync: false,
};

// ---------------------------------------------------------------------------
// Three.js Scene & Studio Shaders (Clay, Gloss Clay, Normals, Depth, Delta, Lock Mask)
// ---------------------------------------------------------------------------
const renderer = new THREE.WebGLRenderer({ canvas: els.glCanvas, antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.02;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x181d23);

const perspCamera = new THREE.PerspectiveCamera(26, 1, 0.04, 60);
perspCamera.position.set(0, 0.9, 3.2);
const orthoCamera = new THREE.OrthographicCamera(-0.8, 0.8, 1.0, -1.0, 0.01, 60);
orthoCamera.position.set(0, 0.9, 3.2);
let activeCamera = orthoCamera;

const controls = new OrbitControls(activeCamera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.1;
controls.enableZoom = false; // Handled directly by our Mac trackpad pinch & wheel gesture controller
controls.minDistance = 0.08;
controls.maxDistance = 12.0;

// Sculptural studio lighting calibrated to match Blender Cycles clay renders (with real soft self-shadows)
const hemiLight = new THREE.HemisphereLight(0xdce6f0, 0x1e242c, 0.40);
scene.add(hemiLight);

const keyLight = new THREE.DirectionalLight(0xfff7ee, 1.85);
keyLight.castShadow = true;
keyLight.shadow.mapSize.set(2048, 2048);
keyLight.shadow.bias = -0.00018;
keyLight.shadow.normalBias = 0.0022;
keyLight.shadow.radius = 2.5;
scene.add(keyLight);
scene.add(keyLight.target);

const fillLight = new THREE.DirectionalLight(0xa8c4e0, 0.52);
fillLight.position.set(-2.6, 1.1, 1.8);
scene.add(fillLight);

const rimLight = new THREE.DirectionalLight(0xeef5ff, 0.82);
rimLight.position.set(-0.5, 2.3, -3.0);
scene.add(rimLight);

function fitShadowCameraToBbox() {
  const { minY, maxY, cx, cz } = state.bbox;
  const h = Math.max(0.25, maxY - minY);
  const cy = 0.5 * (minY + maxY);
  const half = Math.max(0.26, h * 0.62);
  keyLight.target.position.set(cx, cy, cz);
  keyLight.target.updateMatrixWorld();
  keyLight.shadow.camera.left = -half;
  keyLight.shadow.camera.right = half;
  keyLight.shadow.camera.top = half;
  keyLight.shadow.camera.bottom = -half;
  keyLight.shadow.camera.near = 0.2;
  keyLight.shadow.camera.far = 8.0;
  keyLight.shadow.camera.updateProjectionMatrix();
}

function updateKeyLight() {
  const deg = Number(els.lightAngle.value);
  const rad = (deg * Math.PI) / 180;
  const { minY, maxY, cx, cz } = state.bbox;
  const cy = 0.5 * (minY + maxY);
  const h = Math.max(0.3, maxY - minY);
  const r = Math.max(1.8, h * 1.9);
  keyLight.position.set(cx + Math.sin(rad) * r, cy + h * 0.85, cz + Math.cos(rad) * r);
  fitShadowCameraToBbox();
}
updateKeyLight();

const clayMaterial = new THREE.MeshStandardMaterial({
  color: 0xbdbab5,
  roughness: 0.62,
  metalness: 0.0,
});

// High-contrast glossy Chavant sculptor clay — makes subtle micro-relief & sawtooth pop immediately
const glossClayMaterial = new THREE.MeshPhysicalMaterial({
  color: 0x8e7c6d,
  roughness: 0.28,
  metalness: 0.04,
  clearcoat: 0.55,
  clearcoatRoughness: 0.22,
});

// Direct GPU On-Sculpt Error Map shader (0°..35° normal angular error + silhouette spill painted onto 3D mesh!)
const texLoader = new THREE.TextureLoader();
const dummyWhiteTex = new THREE.DataTexture(new Uint8Array([255, 255, 255, 255]), 1, 1);
dummyWhiteTex.needsUpdate = true;

const errorUniforms = {
  uRefNormalTex: { value: dummyWhiteTex },
  uRefMaskTex: { value: dummyWhiteTex },
  uHasNormal: { value: 0.0 },
  uHasMask: { value: 0.0 },
  uBaseTarget: { value: new THREE.Vector3() },
  uRefRight: { value: new THREE.Vector3(1, 0, 0) },
  uRefUp: { value: new THREE.Vector3(0, 1, 0) },
  uRefBack: { value: new THREE.Vector3(0, 0, 1) },
  uRefWorldW: { value: 1.3 },
  uRefWorldH: { value: 1.95 },
  uIsOrtho: { value: 1.0 },
  uCamDist: { value: 4.0 },
  uNormalSign: { value: new THREE.Vector2(-1.0, 1.0) },
};

const normalMaterial = new THREE.ShaderMaterial({
  uniforms: {
    uNormalSign: errorUniforms.uNormalSign,
  },
  vertexShader: `
    #include <common>
    #include <morphtarget_pars_vertex>
    varying vec3 vViewNorm;
    void main() {
      #include <beginnormal_vertex>
      #include <morphnormal_vertex>
      #include <begin_vertex>
      #include <morphtarget_vertex>
      vViewNorm = normalize(normalMatrix * objectNormal);
      gl_Position = projectionMatrix * modelViewMatrix * vec4(transformed, 1.0);
    }
  `,
  fragmentShader: `
    uniform vec2 uNormalSign;
    varying vec3 vViewNorm;
    void main() {
      vec3 n = normalize(vViewNorm);
      // Match the loaded Reference Normal map's (X, Y) axis convention so identical
      // surfaces show identical RGB colors side by side in Reference vs 3D Normals!
      vec3 vis = vec3(n.x * uNormalSign.x, n.y * uNormalSign.y, n.z);
      gl_FragColor = vec4(clamp(vis * 0.5 + 0.5, 0.0, 1.0), 1.0);
    }
  `,
});

const depthUniforms = {
  uNear: { value: 0.4 },
  uFar: { value: 1.4 },
};
const depthMaterial = new THREE.ShaderMaterial({
  uniforms: depthUniforms,
  vertexShader: `
    #include <common>
    #include <morphtarget_pars_vertex>
    varying float vViewZ;
    void main() {
      #include <begin_vertex>
      #include <morphtarget_vertex>
      vec4 mvPos = modelViewMatrix * vec4(transformed, 1.0);
      vViewZ = -mvPos.z;
      gl_Position = projectionMatrix * mvPos;
    }
  `,
  fragmentShader: `
    uniform float uNear;
    uniform float uFar;
    varying float vViewZ;
    void main() {
      float t = 1.0 - clamp((vViewZ - uNear) / max(0.001, uFar - uNear), 0.0, 1.0);
      float g = mix(0.06, 0.98, t);
      gl_FragColor = vec4(vec3(g), 1.0);
    }
  `,
});

const vertexColorMaterial = new THREE.MeshStandardMaterial({
  vertexColors: true,
  roughness: 0.50,
  metalness: 0.02,
});

const errorMapMaterial = new THREE.ShaderMaterial({
  uniforms: errorUniforms,
  vertexShader: `
    varying vec3 vWorldPos;
    varying vec3 vWorldNorm;
    void main() {
      vec4 wp = modelMatrix * vec4(position, 1.0);
      vWorldPos = wp.xyz;
      vWorldNorm = normalize(mat3(modelMatrix) * normal);
      gl_Position = projectionMatrix * viewMatrix * wp;
    }
  `,
  fragmentShader: `
    uniform sampler2D uRefNormalTex;
    uniform sampler2D uRefMaskTex;
    uniform float uHasNormal;
    uniform float uHasMask;
    uniform vec3 uBaseTarget;
    uniform vec3 uRefRight;
    uniform vec3 uRefUp;
    uniform vec3 uRefBack;
    uniform float uRefWorldW;
    uniform float uRefWorldH;
    uniform float uIsOrtho;
    uniform float uCamDist;
    uniform vec2 uNormalSign;
    varying vec3 vWorldPos;
    varying vec3 vWorldNorm;

    vec3 errorRamp(float t) {
      vec3 c0 = vec3(0.11, 0.62, 0.53); // 0 deg: clean teal-emerald
      vec3 c1 = vec3(0.22, 0.79, 0.42); // ~8 deg: soft green
      vec3 c2 = vec3(0.90, 0.81, 0.22); // ~17 deg: warm yellow
      vec3 c3 = vec3(0.94, 0.51, 0.16); // ~26 deg: orange
      vec3 c4 = vec3(0.90, 0.20, 0.20); // 35+ deg: vivid red
      if (t < 0.24) return mix(c0, c1, t / 0.24);
      if (t < 0.50) return mix(c1, c2, (t - 0.24) / 0.26);
      if (t < 0.76) return mix(c2, c3, (t - 0.50) / 0.26);
      return mix(c3, c4, clamp((t - 0.76) / 0.24, 0.0, 1.0));
    }

    void main() {
      vec3 N = normalize(vWorldNorm);
      vec3 lightDir = normalize(vec3(0.42, 0.72, 0.62));
      float shade = 0.74 + 0.26 * clamp(dot(N, lightDir), 0.0, 1.0);

      vec3 rel = vWorldPos - uBaseTarget;
      float rx = dot(rel, uRefRight);
      float ry = dot(rel, uRefUp);
      float rz = dot(rel, uRefBack);
      float pScale = uIsOrtho > 0.5 ? 1.0 : (uCamDist / max(0.05, uCamDist - rz));
      float u = 0.5 + (rx * pScale) / max(1e-4, uRefWorldW);
      float v = 0.5 + (ry * pScale) / max(1e-4, uRefWorldH);

      vec3 nRen = normalize(vec3(dot(N, uRefRight), dot(N, uRefUp), dot(N, uRefBack)));

      // Unseen surface (facing away from active reference camera or outside frame)
      if (u < 0.0 || u > 1.0 || v < 0.0 || v > 1.0 || nRen.z < 0.06) {
        vec3 unseenCol = vec3(0.20, 0.24, 0.28) * (0.65 + 0.35 * clamp(dot(N, normalize(cameraPosition - vWorldPos)), 0.0, 1.0));
        gl_FragColor = vec4(unseenCol, 1.0);
        return;
      }

      // Silhouette spill check: 3D surface poking outside the 2D reference silhouette mask
      if (uHasMask > 0.5) {
        float mVal = texture2D(uRefMaskTex, vec2(u, v)).r;
        if (mVal < 0.45) {
          vec3 spillCol = vec3(0.95, 0.28, 0.62) * shade;
          gl_FragColor = vec4(spillCol, 1.0);
          return;
        }
      }

      if (uHasNormal < 0.5) {
        gl_FragColor = vec4(vec3(0.55, 0.58, 0.62) * shade, 1.0);
        return;
      }

      vec3 refRgb = texture2D(uRefNormalTex, vec2(u, v)).rgb;
      vec3 nRef = normalize(vec3(
        (refRgb.r * 2.0 - 1.0) * uNormalSign.x,
        (refRgb.g * 2.0 - 1.0) * uNormalSign.y,
        max(0.02, refRgb.b * 2.0 - 1.0)
      ));
      float errDeg = degrees(acos(clamp(dot(nRen, nRef), -1.0, 1.0)));
      float t = clamp(errDeg / 35.0, 0.0, 1.0);
      vec3 col = errorRamp(t) * shade;
      gl_FragColor = vec4(col, 1.0);
    }
  `,
});

function loadLinearTexture(url) {
  if (state.texCache.has(url)) {
    return state.texCache.get(url);
  }
  const p = new Promise((resolve, reject) => {
    texLoader.load(
      url,
      (tex) => {
        tex.colorSpace = THREE.NoColorSpace;
        tex.minFilter = THREE.LinearFilter;
        tex.magFilter = THREE.LinearFilter;
        tex.wrapS = THREE.ClampToEdgeWrapping;
        tex.wrapT = THREE.ClampToEdgeWrapping;
        tex.needsUpdate = true;
        resolve(tex);
      },
      undefined,
      reject
    );
  });
  state.texCache.set(url, p);
  return p;
}

function detectNormalMapSign(normalTex, spec) {
  const img = normalTex?.image;
  if (!img || state.sculptMeshes.length === 0 || !spec) return new THREE.Vector2(-1, 1);
  const w = 128;
  const h = 128;
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  const ctx = c.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(img, 0, 0, w, h);
  const data = ctx.getImageData(0, 0, w, h).data;

  // Sample up to ~500 well-facing vertices on the body mesh to auto-match polarity (Lotus vs Nano Banana)
  const mesh = state.sculptMeshes[0];
  const pos = mesh.geometry.attributes.position.array;
  const norm = mesh.geometry.attributes.normal.array;
  const nVerts = pos.length / 3;
  const stride = Math.max(1, Math.floor(nVerts / 700));
  const scores = [0, 0, 0, 0];
  const combos = [
    [-1, 1],
    [1, 1],
    [-1, -1],
    [1, -1],
  ];
  const wp = new THREE.Vector3();
  const wn = new THREE.Vector3();
  const rel = new THREE.Vector3();

  for (let i = 0; i < nVerts; i += stride) {
    wn.set(norm[i * 3], norm[i * 3 + 1], norm[i * 3 + 2]).normalize();
    const nz = wn.dot(spec.backDir);
    if (nz < 0.45) continue;
    wp.set(pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]);
    rel.copy(wp).sub(spec.baseTarget);
    const rx = rel.dot(spec.right);
    const ry = rel.dot(spec.up);
    const rz = rel.dot(spec.backDir);
    const ps = spec.mode === 'ortho' ? 1.0 : spec.dist / Math.max(0.05, spec.dist - rz);
    const u = 0.5 + (rx * ps) / spec.refWorldW;
    const v = 0.5 + (ry * ps) / spec.refWorldH;
    if (u <= 0.05 || u >= 0.95 || v <= 0.05 || v >= 0.95) continue;
    const px = Math.min(w - 1, Math.max(0, Math.floor(u * w)));
    const py = Math.min(h - 1, Math.max(0, Math.floor((1 - v) * h)));
    const off = (py * w + px) * 4;
    const rr = data[off] / 127.5 - 1.0;
    const gg = data[off + 1] / 127.5 - 1.0;
    const bb = Math.max(0.02, data[off + 2] / 127.5 - 1.0);
    const inv = 1.0 / Math.max(1e-6, Math.sqrt(rr * rr + gg * gg + bb * bb));
    const nxRen = wn.dot(spec.right);
    const nyRen = wn.dot(spec.up);
    for (let k = 0; k < 4; k++) {
      const [sx, sy] = combos[k];
      scores[k] += (sx * rr * nxRen + sy * gg * nyRen + bb * nz) * inv;
    }
  }
  let best = 0;
  for (let k = 1; k < 4; k++) {
    if (scores[k] > scores[best]) best = k;
  }
  return new THREE.Vector2(combos[best][0], combos[best][1]);
}

async function refreshErrorMapUniforms() {
  const m = state.manifest;
  const spec = state.camRef;
  if (!m || !spec) return;
  const view = m.views[state.viewIdx];
  if (!view) return;
  const ch = view.channels || {};

  errorUniforms.uBaseTarget.value.copy(spec.baseTarget);
  errorUniforms.uRefRight.value.copy(spec.right);
  errorUniforms.uRefUp.value.copy(spec.up);
  errorUniforms.uRefBack.value.copy(spec.backDir);
  errorUniforms.uRefWorldW.value = spec.refWorldW;
  errorUniforms.uRefWorldH.value = spec.refWorldH;
  errorUniforms.uIsOrtho.value = spec.mode === 'ortho' ? 1.0 : 0.0;
  errorUniforms.uCamDist.value = spec.dist;

  const seq = ++state.errorLoadSeq;
  const normUrl = ch.normal ? `${BASE_URL}/${state.subjectId}/${ch.normal}` : null;
  const maskUrl = ch.mask ? `${BASE_URL}/${state.subjectId}/${ch.mask}` : null;

  try {
    const [normTex, maskTex] = await Promise.all([
      normUrl ? loadLinearTexture(normUrl) : Promise.resolve(null),
      maskUrl ? loadLinearTexture(maskUrl) : Promise.resolve(null),
    ]);
    if (seq !== state.errorLoadSeq) return;
    if (normTex) {
      errorUniforms.uRefNormalTex.value = normTex;
      errorUniforms.uHasNormal.value = 1.0;
      errorUniforms.uNormalSign.value.copy(detectNormalMapSign(normTex, spec));
    } else {
      errorUniforms.uHasNormal.value = 0.0;
    }
    if (maskTex) {
      errorUniforms.uRefMaskTex.value = maskTex;
      errorUniforms.uHasMask.value = 1.0;
    } else {
      errorUniforms.uHasMask.value = 0.0;
    }
  } catch (_) {
    if (seq === state.errorLoadSeq) {
      errorUniforms.uHasNormal.value = 0.0;
      errorUniforms.uHasMask.value = 0.0;
    }
  }
}

const gtMaterial = new THREE.MeshBasicMaterial({
  color: 0x4ecdc4,
  wireframe: true,
  transparent: true,
  opacity: 0.28,
});

const loader = new GLTFLoader();

function heatmapColor(mm) {
  const t = Math.min(1.0, Math.max(0.0, mm / 12.0));
  const stops = [
    [0.00, [0.15, 0.20, 0.25]],
    [0.20, [0.14, 0.62, 0.78]],
    [0.48, [0.35, 0.84, 0.55]],
    [0.74, [0.96, 0.77, 0.19]],
    [1.00, [0.91, 0.30, 0.24]],
  ];
  for (let i = 0; i < stops.length - 1; i++) {
    const [t0, c0] = stops[i];
    const [t1, c1] = stops[i + 1];
    if (t <= t1) {
      const f = (t - t0) / Math.max(1e-5, t1 - t0);
      return [
        c0[0] + (c1[0] - c0[0]) * f,
        c0[1] + (c1[1] - c0[1]) * f,
        c0[2] + (c1[2] - c0[2]) * f,
      ];
    }
  }
  return stops[stops.length - 1][1];
}

function hasPerStepGlbs() {
  const stages = state.manifest?.stages || [];
  return stages.length > 0 && stages.every((s) => Boolean(s.glb));
}

function loadStepGlbArrays(glbRelPath) {
  if (state.stepGlbCache.has(glbRelPath)) {
    return state.stepGlbCache.get(glbRelPath);
  }
  const p = loader.loadAsync(`${BASE_URL}/${state.subjectId}/${glbRelPath}`).then((gltf) => {
    const meshes = [];
    gltf.scene.traverse((obj) => {
      if (obj.isMesh) {
        if (!obj.geometry.attributes.normal) {
          obj.geometry.computeVertexNormals();
        }
        meshes.push({
          pos: new Float32Array(obj.geometry.attributes.position.array),
          norm: new Float32Array(obj.geometry.attributes.normal.array),
        });
      }
    });
    return meshes;
  });
  state.stepGlbCache.set(glbRelPath, p);
  return p;
}

function getStagePositions(mesh, stageKey) {
  const bm = state.baseMorphData.get(mesh.uuid);
  if (!bm) {
    return new Float32Array(mesh.geometry.attributes.position.array);
  }
  const n3 = bm.basePos.length;
  const out = new Float32Array(bm.basePos);
  if (stageKey === 'template') return out;
  const targetArr = bm.targets.get(stageKey);
  if (targetArr) {
    for (let i = 0; i < n3; i++) {
      out[i] = bm.relative ? out[i] + targetArr[i] : targetArr[i];
    }
  }
  return out;
}

async function recomputeStageDeltaColors() {
  if (!state.manifest || state.sculptMeshes.length === 0) return;
  const stages = state.manifest.stages || [];
  const curStage = stages[state.stageIdx];
  const prevStage = stages[Math.max(0, state.stageIdx - 1)];
  if (!curStage) return;

  if (hasPerStepGlbs()) {
    const [curArrs, prevArrs] = await Promise.all([
      loadStepGlbArrays(curStage.glb),
      loadStepGlbArrays(prevStage.glb),
    ]);
    // If vertex count differs between stages (e.g. growing Sequence meshes), reload active GLB cleanly!
    const mismatch = state.sculptMeshes.some((mesh, mi) => {
      const c = curArrs[mi];
      return !c || c.pos.length !== mesh.geometry.attributes.position.array.length;
    }) || curArrs.length !== state.sculptMeshes.length;
    if (mismatch) {
      await loadActiveGlb();
      return;
    }

    for (let mi = 0; mi < state.sculptMeshes.length; mi++) {
      const mesh = state.sculptMeshes[mi];
      const geom = mesh.geometry;
      const curPos = curArrs[mi]?.pos;
      const prevPos = prevArrs[mi]?.pos;
      if (!curPos || !prevPos || curPos.length !== geom.attributes.position.array.length) continue;
      const n = curPos.length / 3;
      const colors = new Float32Array(n * 3);
      for (let i = 0; i < n; i++) {
        const dx = (curPos[i * 3] - prevPos[i * 3]) * state.stageBlend;
        const dy = (curPos[i * 3 + 1] - prevPos[i * 3 + 1]) * state.stageBlend;
        const dz = (curPos[i * 3 + 2] - prevPos[i * 3 + 2]) * state.stageBlend;
        const mm = Math.sqrt(dx * dx + dy * dy + dz * dz) * 1000.0;
        const [r, g, b] = heatmapColor(mm);
        colors[i * 3] = r;
        colors[i * 3 + 1] = g;
        colors[i * 3 + 2] = b;
      }
      geom.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    }
    return;
  }

  for (const mesh of state.sculptMeshes) {
    const geom = mesh.geometry;
    const n = geom.attributes.position.count;
    const curPos = getStagePositions(mesh, curStage.key);
    const prevPos = getStagePositions(mesh, prevStage.key);
    const colors = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
      const dx = (curPos[i * 3] - prevPos[i * 3]) * state.stageBlend;
      const dy = (curPos[i * 3 + 1] - prevPos[i * 3 + 1]) * state.stageBlend;
      const dz = (curPos[i * 3 + 2] - prevPos[i * 3 + 2]) * state.stageBlend;
      const mm = Math.sqrt(dx * dx + dy * dy + dz * dz) * 1000.0;
      const [r, g, b] = heatmapColor(mm);
      colors[i * 3] = r;
      colors[i * 3 + 1] = g;
      colors[i * 3 + 2] = b;
    }
    geom.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  }
}

function applyLockMaskColors() {
  for (const mesh of state.sculptMeshes) {
    const geom = mesh.geometry;
    const n = geom.attributes.position.count;
    const saved = state.origLockColors.get(mesh.uuid);
    const colors = new Float32Array(n * 3);
    if (saved) {
      const stride = saved.length / n;
      for (let i = 0; i < n; i++) {
        // R channel encodes front_lock (1=locked, 0=unlocked)
        const lock = Math.max(0, Math.min(1, saved[i * stride]));
        // Locked -> cool emerald/teal (#22c593), Unlocked -> warm amber (#f0a028)
        colors[i * 3 + 0] = 0.94 * (1 - lock) + 0.14 * lock;
        colors[i * 3 + 1] = 0.62 * (1 - lock) + 0.78 * lock;
        colors[i * 3 + 2] = 0.16 * (1 - lock) + 0.58 * lock;
      }
    } else {
      // Fallback: compute approximate front-facing lock from vertex normals (+Z = front in glTF)
      const nAttr = geom.attributes.normal;
      for (let i = 0; i < n; i++) {
        const nz = nAttr ? nAttr.array[i * 3 + 2] : 0;
        const lock = THREE.MathUtils.clamp((nz + 0.2) / 0.55, 0, 1);
        colors[i * 3 + 0] = 0.94 * (1 - lock) + 0.14 * lock;
        colors[i * 3 + 1] = 0.62 * (1 - lock) + 0.78 * lock;
        colors[i * 3 + 2] = 0.16 * (1 - lock) + 0.58 * lock;
      }
    }
    geom.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  }
}

async function applyStageMorphs() {
  if (!state.manifest || state.sculptMeshes.length === 0) return;
  const stages = state.manifest.stages || [];
  const curStage = stages[state.stageIdx];
  const prevStage = stages[Math.max(0, state.stageIdx - 1)];

  els.prevStepBtn.disabled = state.useL2 || state.stageIdx <= 0 || stages.length === 0;
  els.nextStepBtn.disabled = state.useL2 || state.stageIdx >= stages.length - 1 || stages.length === 0;
  els.stageBlend.disabled = state.useL2 || stages.length <= 1;

  if (!curStage) {
    return;
  }

  const wCur = state.stageBlend;
  const wPrev = 1.0 - state.stageBlend;

  if (hasPerStepGlbs()) {
    // True full-resolution per-step L2 GLBs with exact per-step vertex normals!
    const seq = ++state.stepLoadSeq;
    const needPrev = state.stageIdx > 0 && (wPrev > 1e-4 || state.sculptMode === 'delta');
    const [curArrs, prevArrs] = await Promise.all([
      loadStepGlbArrays(curStage.glb),
      needPrev ? loadStepGlbArrays(prevStage.glb) : Promise.resolve(null),
    ]);
    if (seq !== state.stepLoadSeq) return; // superseded by newer click/scrub

    // If vertex count differs between stages (e.g. growing Sequence meshes), reload active GLB cleanly!
    const mismatch = state.sculptMeshes.some((mesh, mi) => {
      const c = curArrs[mi];
      return !c || c.pos.length !== mesh.geometry.attributes.position.array.length;
    }) || curArrs.length !== state.sculptMeshes.length;
    if (mismatch) {
      await loadActiveGlb();
      return;
    }

    for (let mi = 0; mi < state.sculptMeshes.length; mi++) {
      const mesh = state.sculptMeshes[mi];
      const geom = mesh.geometry;
      const c = curArrs[mi];
      if (!c || c.pos.length !== geom.attributes.position.array.length) continue;
      const posArr = geom.attributes.position.array;
      const normArr = geom.attributes.normal.array;
      if (needPrev && prevArrs && prevArrs[mi] && wPrev > 1e-4) {
        const p = prevArrs[mi];
        const n3 = posArr.length;
        for (let i = 0; i < n3; i += 3) {
          posArr[i]     = p.pos[i] * wPrev     + c.pos[i] * wCur;
          posArr[i + 1] = p.pos[i + 1] * wPrev + c.pos[i + 1] * wCur;
          posArr[i + 2] = p.pos[i + 2] * wPrev + c.pos[i + 2] * wCur;
          const nx = p.norm[i] * wPrev     + c.norm[i] * wCur;
          const ny = p.norm[i + 1] * wPrev + c.norm[i + 1] * wCur;
          const nz = p.norm[i + 2] * wPrev + c.norm[i + 2] * wCur;
          const inv = 1.0 / Math.max(1e-8, Math.sqrt(nx * nx + ny * ny + nz * nz));
          normArr[i]     = nx * inv;
          normArr[i + 1] = ny * inv;
          normArr[i + 2] = nz * inv;
        }
      } else {
        posArr.set(c.pos);
        normArr.set(c.norm);
      }
      geom.attributes.position.needsUpdate = true;
      geom.attributes.normal.needsUpdate = true;
    }
  } else {
    // Morph-target GLB: apply exact morphed positions AND recompute true vertex normals
    // (fixes stale Step-0 template normals when GLB omits morphAttributes.normal!)
    for (const mesh of state.sculptMeshes) {
      const bm = state.baseMorphData.get(mesh.uuid);
      if (!bm) continue;
      const geom = mesh.geometry;
      const curPos = getStagePositions(mesh, curStage.key);
      const prevPos = state.stageIdx > 0 ? getStagePositions(mesh, prevStage.key) : curPos;
      const posArr = geom.attributes.position.array;
      const n3 = posArr.length;
      if (state.stageIdx > 0 && wPrev > 1e-4) {
        for (let i = 0; i < n3; i++) {
          posArr[i] = prevPos[i] * wPrev + curPos[i] * wCur;
        }
      } else {
        posArr.set(curPos);
      }
      if (mesh.morphTargetInfluences) {
        mesh.morphTargetInfluences.fill(0);
      }
      geom.attributes.position.needsUpdate = true;
      geom.computeVertexNormals();
    }
  }

  if (state.sculptMode === 'delta') {
    await recomputeStageDeltaColors();
  } else if (state.sculptMode === 'lock') {
    applyLockMaskColors();
  }

  updateGlStatus();
}

function updateGlStatus() {
  const charName = state.character?.name || state.manifest?.title || state.subjectId || '';
  const kindLabel = state.isExperiment
    ? `Experiment · ${state.sculptEntry?.label || ''}`
    : `Main · ${state.sculptEntry?.label || ''}`;
  const stages = state.manifest?.stages || [];
  const curStage = stages[state.stageIdx];
  const stepTxt = state.useL2
    ? 'L2 508k Master'
    : (curStage && stages.length > 1 ? curStage.label : '');
  const parts = [charName, kindLabel, stepTxt, '[ / ] step · C snap'].filter(Boolean);
  els.glStatus.textContent = parts.join('  ·  ');
}

function applySculptMaterial() {
  const matMap = {
    clay: clayMaterial,
    gloss: glossClayMaterial,
    error: errorMapMaterial,
    normal: normalMaterial,
    depth: depthMaterial,
    delta: vertexColorMaterial,
    lock: vertexColorMaterial,
  };
  const labelMap = {
    clay: 'Studio Clay',
    gloss: 'Gloss Chavant Clay',
    error: 'On-Sculpt Error Map',
    normal: 'Camera Normals',
    depth: 'Linear Z-Depth',
    delta: 'Step Δ Heatmap (mm)',
    lock: 'Front-Lock Protection Mask',
  };
  const mat = matMap[state.sculptMode] || clayMaterial;
  mat.wireframe = state.wireframe;
  for (const m of state.sculptMeshes) {
    m.material = mat;
  }
  if (state.sculptMode === 'error' || state.sculptMode === 'normal') {
    refreshErrorMapUniforms();
  } else if (state.sculptMode === 'delta') {
    recomputeStageDeltaColors();
  } else if (state.sculptMode === 'lock') {
    applyLockMaskColors();
  }
  els.errorLegend.hidden = state.sculptMode !== 'error';
  els.deltaLegend.hidden = state.sculptMode !== 'delta';
  els.lockLegend.hidden = state.sculptMode !== 'lock';
  els.glModeBadge.textContent = labelMap[state.sculptMode] || 'Clay';
  for (const btn of els.sculptModeTabs.querySelectorAll('button')) {
    btn.classList.toggle('active', btn.dataset.mode === state.sculptMode);
  }
  const ctaBtn = document.getElementById('toggleErrorOverlayBtn');
  if (ctaBtn) {
    ctaBtn.classList.toggle('active', state.sculptMode === 'error');
    ctaBtn.textContent = state.sculptMode === 'error'
      ? 'Hide Errors on 3D Sculpt (Back to Clay)'
      : 'Highlight Errors on 3D Sculpt';
  }
}

// ---------------------------------------------------------------------------
// Exact Shared 2D <-> 3D Camera Framing & Mac Trackpad Sync Engine
// ---------------------------------------------------------------------------
const MIN_ZOOM = 0.55;
const MAX_ZOOM = 14.0;
const MAX_PAN = 0.85;

function isSingleViewRefChannel() {
  return state.refChannel !== 'plate' && state.refChannel !== 'detail_audit';
}

function computeRefCameraSpec() {
  if (!state.manifest) return null;
  const view = state.manifest.views[state.viewIdx];
  if (!view || !view.camera) return null;
  const c = view.camera;
  const mode = String(c.camera_mode || c.mode || 'pinhole').toLowerCase();
  const [tx, ty, tz] = c.target_gltf_m || [0, 0.85, 0];
  const az = ((c.azimuth_deg || 0) * Math.PI) / 180;
  const el = ((c.elevation_deg || 0) * Math.PI) / 180;
  const dist = Number(c.distance_m) > 0 ? Number(c.distance_m) : 3.6;

  // Unit vector from target toward camera
  const backDir = new THREE.Vector3(
    Math.sin(az) * Math.cos(el),
    Math.sin(el),
    Math.cos(az) * Math.cos(el)
  ).normalize();
  const worldUp = new THREE.Vector3(0, 1, 0);
  const forward = backDir.clone().negate();
  let right = new THREE.Vector3().crossVectors(forward, worldUp);
  if (right.lengthSq() < 1e-8) {
    right = new THREE.Vector3(1, 0, 0);
  } else {
    right.normalize();
  }
  const up = new THREE.Vector3().crossVectors(right, forward).normalize();

  const imgW = Number(c.width) > 0 ? Number(c.width) : 512;
  const imgH = Number(c.height) > 0 ? Number(c.height) : 768;
  const refAspect = imgW / imgH;

  let refWorldW;
  let refWorldH;
  if (mode === 'ortho' && Number(c.ortho_scale_m) > 0) {
    // Matches Blender camera.sensor_fit = 'HORIZONTAL' exactly
    refWorldW = Number(c.ortho_scale_m);
    refWorldH = refWorldW / refAspect;
  } else {
    const focal = Number(c.focal_mm) > 0 ? Number(c.focal_mm) : 85.0;
    const sensorW = Number(c.sensor_width_mm) > 0 ? Number(c.sensor_width_mm) : 36.0;
    refWorldW = dist * (sensorW / Math.max(10.0, focal));
    refWorldH = refWorldW / refAspect;
  }

  return {
    mode,
    baseTarget: new THREE.Vector3(tx, ty, tz),
    backDir,
    right,
    up,
    dist,
    refAspect,
    refWorldW,
    refWorldH,
  };
}

function getRefImageFitSize() {
  const rect = els.refViewport.getBoundingClientRect();
  const vw = Math.max(1, rect.width);
  const vh = Math.max(1, rect.height);
  const img = els.refImage;
  const natW = img.naturalWidth || (state.manifest?.views?.[state.viewIdx]?.camera?.width || 512);
  const natH = img.naturalHeight || (state.manifest?.views?.[state.viewIdx]?.camera?.height || 768);
  const scale = Math.min(vw / natW, vh / natH);
  return { vw, vh, fitW: natW * scale, fitH: natH * scale };
}

function getGlViewWorldSize(zoom = state.zoom) {
  const spec = state.camRef;
  const rect = els.glContainer.getBoundingClientRect();
  const gw = Math.max(1, rect.width);
  const gh = Math.max(1, rect.height);
  const glAspect = gw / gh;
  if (!spec) return { gw, gh, glAspect, viewW: 1.6 / zoom, viewH: 1.6 / (zoom * glAspect) };

  // Fit reference rectangle (refWorldW x refWorldH) identically to object-fit: contain!
  let baseH;
  let baseW;
  if (glAspect >= spec.refAspect) {
    baseH = spec.refWorldH;
    baseW = baseH * glAspect;
  } else {
    baseW = spec.refWorldW;
    baseH = baseW / glAspect;
  }
  return {
    gw,
    gh,
    glAspect,
    viewW: baseW / Math.max(MIN_ZOOM, zoom),
    viewH: baseH / Math.max(MIN_ZOOM, zoom),
  };
}

function updateZoomReadouts() {
  const active2d = (state.syncEnabled && isSingleViewRefChannel())
    ? { zoom: state.zoom, panU: state.panU, panV: state.panV }
    : state.ref2d;
  const zTxt = `${state.zoom.toFixed(1)}×`;
  els.resetViewBtn.textContent = zTxt;
  const z2dTxt = `${active2d.zoom.toFixed(1)}×`;
  if (!isSingleViewRefChannel()) {
    els.refZoomHint.textContent = `${z2dTxt} · Pinch zoom · 2-finger pan`;
  } else if (state.syncEnabled) {
    els.refZoomHint.textContent = active2d.zoom > 1.05
      ? `${z2dTxt} · Synced · Dbl-click reset`
      : `${z2dTxt} · Synced · Pinch zoom · 2-finger pan`;
  } else {
    els.refZoomHint.textContent = `${z2dTxt} · Unsynced · Pinch zoom · 2-finger pan`;
  }
}

function apply2DTransform() {
  const active = (state.syncEnabled && isSingleViewRefChannel())
    ? { zoom: state.zoom, panU: state.panU, panV: state.panV }
    : state.ref2d;
  const { fitW, fitH } = getRefImageFitSize();
  // Point (panU, panV) moves to viewport center:
  // CSS +X is right (+u), CSS +Y is down (-v).
  const tx = -active.panU * fitW * active.zoom;
  const ty = active.panV * fitH * active.zoom;
  els.refImage.style.transform = `translate(${tx.toFixed(2)}px, ${ty.toFixed(2)}px) scale(${active.zoom.toFixed(4)})`;
  updateZoomReadouts();
}

function apply3DCameraFromShared({ snapOrientation = false } = {}) {
  const spec = state.camRef;
  if (!spec) return;

  state.isApplyingSync = true;
  try {
    const desiredCam = spec.mode === 'ortho' ? orthoCamera : perspCamera;
    if (activeCamera !== desiredCam) {
      activeCamera = desiredCam;
      controls.object = activeCamera;
    }

    const { glAspect, viewW, viewH } = getGlViewWorldSize(state.zoom);
    const target3D = spec.baseTarget.clone()
      .addScaledVector(spec.right, state.panU * spec.refWorldW)
      .addScaledVector(spec.up, state.panV * spec.refWorldH);

    // Keep current orbit direction unless explicitly snapping back to the reference angle
    let dir;
    if (snapOrientation) {
      dir = spec.backDir.clone();
    } else {
      dir = activeCamera.position.clone().sub(controls.target);
      if (dir.lengthSq() < 1e-8) {
        dir = spec.backDir.clone();
      } else {
        dir.normalize();
      }
    }

    controls.target.copy(target3D);
    activeCamera.position.copy(target3D).addScaledVector(dir, spec.dist);

    if (activeCamera.isOrthographicCamera) {
      activeCamera.left = -viewW * 0.5;
      activeCamera.right = viewW * 0.5;
      activeCamera.top = viewH * 0.5;
      activeCamera.bottom = -viewH * 0.5;
      activeCamera.zoom = 1.0;
      activeCamera.updateProjectionMatrix();
    } else {
      const vfovDeg = THREE.MathUtils.radToDeg(2 * Math.atan((viewH * 0.5) / Math.max(0.1, spec.dist)));
      activeCamera.fov = THREE.MathUtils.clamp(vfovDeg, 2.5, 72);
      activeCamera.aspect = glAspect;
      activeCamera.updateProjectionMatrix();
    }

    controls.update();

    const span = spec.dist < 1.5 ? 0.22 : 0.60;
    depthUniforms.uNear.value = Math.max(0.05, spec.dist - span);
    depthUniforms.uFar.value = spec.dist + span;
  } finally {
    state.isApplyingSync = false;
  }
}

function syncBothViews({ snapOrientation = false } = {}) {
  apply3DCameraFromShared({ snapOrientation });
  apply2DTransform();
}

function resetViewFraming({ snapOrientation = true } = {}) {
  state.zoom = 1.0;
  state.panU = 0.0;
  state.panV = 0.0;
  state.ref2d = { zoom: 1.0, panU: 0.0, panV: 0.0 };
  syncBothViews({ snapOrientation });
}

function snapCameraToCurrentView({ resetZoom = false } = {}) {
  state.camRef = computeRefCameraSpec();
  if (!state.camRef) return;
  if (resetZoom) {
    state.zoom = 1.0;
    state.panU = 0.0;
    state.panV = 0.0;
    state.ref2d = { zoom: 1.0, panU: 0.0, panV: 0.0 };
  }
  syncBothViews({ snapOrientation: true });
}

function focusBodyRegion(regionKey) {
  if (regionKey === 'full') {
    resetViewFraming({ snapOrientation: true });
    return;
  }
  // If user clicked 'back' and we have a back reference angle, switch cleanly to it!
  if (regionKey === 'back' && state.manifest) {
    const backIdx = state.manifest.views.findIndex((v) => v.view_name === 'back');
    if (backIdx >= 0 && backIdx !== state.viewIdx) {
      selectView(backIdx);
      return;
    }
  }

  const { minY, maxY, cx, cz } = state.bbox;
  const h = Math.max(0.3, maxY - minY);
  const presets = {
    head:          { zf: 0.915, spanH: 0.32 },
    clavicles:     { zf: 0.80,  spanH: 0.42 },
    bust:          { zf: 0.70,  spanH: 0.44 },
    abdomen_navel: { zf: 0.58,  spanH: 0.46 },
    pelvis_hips:   { zf: 0.48,  spanH: 0.50 },
    knees:         { zf: 0.29,  spanH: 0.48 },
    calves_ankles: { zf: 0.14,  spanH: 0.48 },
    back:          { zf: 0.65,  spanH: 0.72, azOverride: 180 },
  };
  const p = presets[regionKey];
  if (!p || !state.camRef) return;

  const spec = state.camRef;
  const worldPt = new THREE.Vector3(cx, minY + p.zf * h, cz);
  const rel = worldPt.clone().sub(spec.baseTarget);
  state.panU = THREE.MathUtils.clamp(rel.dot(spec.right) / spec.refWorldW, -MAX_PAN, MAX_PAN);
  state.panV = THREE.MathUtils.clamp(rel.dot(spec.up) / spec.refWorldH, -MAX_PAN, MAX_PAN);
  state.zoom = THREE.MathUtils.clamp(spec.refWorldH / p.spanH, 1.0, MAX_ZOOM);

  syncBothViews({ snapOrientation: !p.azOverride });
  if (p.azOverride != null) {
    const az = (p.azOverride * Math.PI) / 180;
    activeCamera.position.set(
      controls.target.x + Math.sin(az) * spec.dist,
      controls.target.y,
      controls.target.z + Math.cos(az) * spec.dist
    );
    controls.update();
  }
}

// ---------------------------------------------------------------------------
// Reference Pane & Step-Aware Channel Routing
// ---------------------------------------------------------------------------
function getActiveStage() {
  const stages = state.manifest?.stages || [];
  return stages[state.stageIdx] || null;
}

function updateReferencePane() {
  if (!state.manifest) return;
  const view = state.manifest.views[state.viewIdx];
  if (!view) return;
  const ch = view.channels || {};

  // Pure 2D reference channels only (no mixed sculpt comparison collages here!)
  for (const btn of els.refChannelTabs.querySelectorAll('button')) {
    const k = btn.dataset.channel;
    const avail = Boolean(ch[k]);
    btn.disabled = !avail;
    btn.classList.toggle('active', k === state.refChannel && avail);
  }
  if (!ch[state.refChannel]) {
    state.refChannel = 'photo';
    for (const btn of els.refChannelTabs.querySelectorAll('button')) {
      btn.classList.toggle('active', btn.dataset.channel === 'photo');
    }
  }

  const relUrl = ch[state.refChannel];
  if (relUrl) {
    els.refImage.src = `${BASE_URL}/${state.subjectId}/${relUrl}`;
    els.refImage.hidden = false;
    els.refEmpty.hidden = true;
  } else {
    els.refImage.hidden = true;
    els.refEmpty.hidden = false;
  }
  apply2DTransform();

  const viewLabel = view.label || view.view_name || `View ${state.viewIdx + 1}`;
  const srcKey = `${state.refChannel}_source`;
  const srcLabel = ch[srcKey] ? ch[srcKey].replace(/_/g, ' ') : state.refChannel;
  els.refSourceTag.textContent = srcLabel;
  els.refCaption.textContent = `${viewLabel}${view.holdout ? ' [Holdout]' : ''} · ${view.camera.width}×${view.camera.height} · ${view.camera.mode || view.camera.camera_mode} (az ${(view.camera.azimuth_deg || 0).toFixed(0)}°)`;

  // Update Sheet Modal button availability
  const sheets = getActiveSheets();
  els.openSheetsBtn.hidden = !sheets.plate && !sheets.detail_audit && !sheets.hotspots_360;
  if (!els.sheetModal.hidden) {
    renderSheetModal();
  }
}

function getActiveSheets() {
  const m = state.manifest;
  if (!m) return { plate: null, detail_audit: null, hotspots_360: null };
  const view = m.views[state.viewIdx];
  const vn = view?.view_name;
  const curStage = getActiveStage();
  const plate = (curStage?.plates && vn && curStage.plates[vn]) || view?.channels?.plate || null;
  const detail_audit = curStage?.detail_audit_plate || view?.channels?.detail_audit || null;
  const hotspots_360 = curStage?.hotspot_sheet || m.hotspot_sheet || null;
  return { plate, detail_audit, hotspots_360 };
}

function renderSheetModal() {
  const sheets = getActiveSheets();
  for (const btn of els.sheetTabs.querySelectorAll('button')) {
    const k = btn.dataset.sheet;
    const avail = Boolean(sheets[k]);
    btn.disabled = !avail;
    btn.classList.toggle('active', k === state.activeSheetTab && avail);
  }
  if (!sheets[state.activeSheetTab]) {
    state.activeSheetTab = sheets.hotspots_360 ? 'hotspots_360' : (sheets.plate ? 'plate' : 'detail_audit');
  }
  const rel = sheets[state.activeSheetTab];
  if (rel) {
    els.sheetModalImg.src = `${BASE_URL}/${state.subjectId}/${rel}`;
  }
}

function shortViewLabel(v) {
  const map = {
    front: 'Front',
    face: 'Front',
    front_west: 'F-W',
    above: 'Above',
    below: 'Below',
    west: 'West',
    back_west: 'B-W',
    back: 'Back',
    back_east: 'B-E',
    east: 'East',
    front_east: 'F-E',
    obliqueLeft: 'Left ¾',
    obliqueRight: 'Right ¾',
    left_45: 'Left 45°',
    right_45: 'Right 45°',
  };
  return map[v.view_name] || (v.label || v.view_name).replace(/\s*\(.*?\)/g, '');
}

function fmtClass(val, goodMax, warnMax, invert = false) {
  if (val == null || Number.isNaN(val)) return '';
  if (invert) return val >= goodMax ? 'ok' : val >= warnMax ? 'warn' : 'bad';
  return val <= goodMax ? 'ok' : val <= warnMax ? 'warn' : 'bad';
}

function syncUrlState() {
  if (!state.character || !state.manifest) return;
  const params = new URLSearchParams();
  params.set('character', state.character.id);
  params.set('subject', state.subjectId);
  const view = state.manifest.views?.[state.viewIdx];
  if (view?.view_name) params.set('view', view.view_name);
  if ((state.manifest.stages || []).length > 1) params.set('stage', String(state.stageIdx));
  if (state.sculptMode && state.sculptMode !== 'clay') params.set('mode', state.sculptMode);
  if (state.refChannel && state.refChannel !== 'photo') params.set('channel', state.refChannel);
  const nextUrl = `${window.location.pathname}?${params.toString()}`;
  window.history.replaceState(null, '', nextUrl);
}

function selectStage(idx) {
  const stages = state.manifest?.stages || [];
  if (stages.length === 0) return;
  state.stageIdx = Math.max(0, Math.min(stages.length - 1, idx));
  if (state.useL2) {
    state.useL2 = false;
    els.l2Toggle.checked = false;
    loadActiveGlb();
  }
  state.stageBlend = 1.0;
  els.stageBlend.value = '1';
  els.stageBlendOut.textContent = '100%';
  if (els.stageSelect) {
    els.stageSelect.value = String(state.stageIdx);
  }

  const curStage = stages[state.stageIdx];
  if (state.autoFollowAngle && curStage && curStage.focus_view) {
    const vIdx = state.manifest.views.findIndex((v) => v.view_name === curStage.focus_view);
    if (vIdx >= 0 && vIdx !== state.viewIdx) {
      selectView(vIdx);
    }
  }
  applyStageMorphs();
  updateReferencePane();
  renderDiagnostics();
  syncUrlState();
}

function selectView(idx) {
  state.viewIdx = idx;
  for (let i = 0; i < els.viewNav.children.length; i++) {
    els.viewNav.children[i].classList.toggle('active', i === state.viewIdx);
  }
  updateReferencePane();
  snapCameraToCurrentView({ resetZoom: true });
  if (state.sculptMode === 'error' || state.sculptMode === 'normal') {
    refreshErrorMapUniforms();
  }
  renderDiagnostics();
  syncUrlState();
}

// ---------------------------------------------------------------------------
// Clean, Actionable Diagnostics Sidebar
// ---------------------------------------------------------------------------
function summarizeRegionStatus(r) {
  const flags = r.flags || [];
  if (flags.length === 0) {
    return { cls: 'ok', text: 'Clean' };
  }
  if (r.sawtooth_px_pct > 2.5) {
    return { cls: 'bad', text: `Sawtooth ${r.sawtooth_px_pct.toFixed(0)}%` };
  }
  if (r.sawtooth_px_pct > 1.2) {
    return { cls: 'warn', text: `Sawtooth ${r.sawtooth_px_pct.toFixed(1)}%` };
  }
  if (r.relief_retention_ratio < 0.65) {
    return { cls: 'bad', text: `Flat (${Math.round(r.relief_retention_ratio * 100)}%)` };
  }
  return { cls: 'warn', text: `Low match (r=${r.relief_corr.toFixed(2)})` };
}

function renderDiagnostics() {
  const m = state.manifest;
  if (!m) return;
  const view = m.views[state.viewIdx];
  const vn = view?.view_name;
  const viewLabel = shortViewLabel(view || { view_name: 'Angle' });
  const d = view?.diagnostics;
  const dg = m.deformation_gate;
  const gt3d = m.ground_truth_3d_mm;
  const stages = m.stages || [];
  const curStage = stages[state.stageIdx];
  const lockStage = stages.length > 1 ? stages[1] : null;

  // Overall status badge
  const la = m.lock_audit;
  if (la && la.mode === 'sequential_perspective_lock') {
    els.overallStatus.textContent = la.lock_preserved ? 'LOCK HELD' : `DRIFT ${la.front_normal_drift_deg}°`;
    els.overallStatus.className = `badge ${la.lock_preserved ? 'ok' : 'bad'}`;
  } else if (dg) {
    els.overallStatus.textContent = dg.inverted_triangles === 0 ? 'CLEAN MESH' : `${dg.inverted_triangles} INV`;
    els.overallStatus.className = `badge ${dg.inverted_triangles === 0 ? 'ok' : 'warn'}`;
  }

  const parts = [];

  // 1. Active Angle Fit Summary (3 clean KPIs + 1-click Highlight Errors on Sculpt button!)
  const dmg360 = curStage?.surface_damage_360 || m.surface_damage_360;
  const dmgView = dmg360?.per_view_damage?.[vn];
  const stepVm = curStage?.per_view_metrics?.[vn];
  const sil = d?.silhouette || {};
  const norm = d?.normal || {};
  const iouVal = stepVm ? stepVm.sil_iou : (sil.iou ?? sil.sil_iou ?? d?.iou);
  const cMedVal = stepVm ? stepVm.contour_med_mm : (sil.contour_median_mm ?? sil.contour_med_mm);
  const normVal = stepVm ? stepVm.normal_med_deg : (norm.calibrated_normal_deg ?? dmgView?.interior_med_deg);
  const isErrorOn = state.sculptMode === 'error';

  parts.push(`
    <div class="card">
      <h3>${viewLabel} Fit</h3>
      <div class="kpi-strip">
        <div class="kpi-box">
          <span class="kpi-label">Normal</span>
          <span class="kpi-val ${fmtClass(normVal, 8.0, 14.0)}">${normVal != null ? `${normVal.toFixed(1)}°` : '—'}</span>
        </div>
        <div class="kpi-box">
          <span class="kpi-label">Silhouette</span>
          <span class="kpi-val ${fmtClass(iouVal, 0.92, 0.85, true)}">${iouVal != null ? iouVal.toFixed(3) : '—'}</span>
        </div>
        <div class="kpi-box">
          <span class="kpi-label">Contour</span>
          <span class="kpi-val ${fmtClass(cMedVal, 2.5, 4.5)}">${cMedVal != null ? `${cMedVal.toFixed(1)}mm` : '—'}</span>
        </div>
      </div>
      <button id="toggleErrorOverlayBtn" class="error-cta-btn ${isErrorOn ? 'active' : ''}">
        ${isErrorOn ? 'Hide Errors on 3D Sculpt (Back to Clay)' : 'Highlight Errors on 3D Sculpt'}
      </button>
    </div>
  `);

  // 2. Build Progression Timeline (click any row to jump directly to that stage!)
  if (stages.length > 1 && stages[0].per_view_metrics) {
    const fBase = lockStage?.per_view_metrics?.front;
    const rows = stages.map((st, idx) => {
      const fm = st.per_view_metrics?.front;
      const wm = st.per_view_metrics?.west;
      const bm = st.per_view_metrics?.back;
      const shortName = st.label.replace(/^\d+\.\s*/, '');
      return `
        <tr class="${idx === state.stageIdx ? 'active' : ''}" data-step-idx="${idx}">
          <td>${idx}. ${shortName}</td>
          <td>${fm?.normal_med_deg != null ? `${fm.normal_med_deg.toFixed(1)}°` : '—'}</td>
          <td>${wm?.normal_med_deg != null ? `${wm.normal_med_deg.toFixed(1)}°` : '—'}</td>
          <td>${bm?.normal_med_deg != null ? `${bm.normal_med_deg.toFixed(1)}°` : '—'}</td>
        </tr>
      `;
    }).join('');

    let lockBanner = '';
    if (curStage && state.stageIdx >= 1 && fBase && curStage.per_view_metrics?.front) {
      const fc = curStage.per_view_metrics.front;
      const dNorm = (fc.normal_med_deg || 0) - (fBase.normal_med_deg || 0);
      const dIou = (fc.sil_iou || 0) - (fBase.sil_iou || 0);
      const ok = dNorm <= 1.2 && dIou >= -0.012;
      lockBanner = `
        <div class="lock-banner ${ok ? 'ok' : 'bad'}">
          <span>Front Lock: ${dNorm >= 0 ? '+' : ''}${dNorm.toFixed(2)}° · IoU ${dIou >= 0 ? '+' : ''}${dIou.toFixed(3)}</span>
          <strong>${ok ? 'HELD' : 'DRIFT'}</strong>
        </div>
      `;
    }

    parts.push(`
      <div class="card">
        <h3>Build Progression <small style="font-weight:400">(click to step)</small></h3>
        <table class="timeline-table">
          <thead>
            <tr><th>Stage</th><th>Front</th><th>West</th><th>Back</th></tr>
          </thead>
          <tbody>${rows}</tbody>
        </table>
        ${lockBanner}
      </div>
    `);
  }

  // 2.5. 360° Surface Damage Audit (never hide rear/side defects behind Front-only stats!)
  if (dmg360 && dmg360.per_view_damage) {
    const vRows = Object.entries(dmg360.per_view_damage).map(([vn, d]) => {
      const wp = d.worst_patch_deg;
      const rim = d.rim_max_cluster_mm;
      const web = d.webbed_pocket_count || 0;
      const warnPatch = wp != null && wp > (vn === 'front' ? 5.0 : 9.0);
      const warnRim = rim != null && rim >= 10.0;
      const cls = d.flagged ? 'bad' : ((d.gouge_px_pct > 0.25 || warnPatch || warnRim || web > 0) ? 'warn' : 'ok');
      const vObj = m.views.find((vv) => vv.view_name === vn);
      const lbl = vObj ? shortViewLabel(vObj) : vn;
      const detailBits = [];
      if (wp != null) detailBits.push(`patch ${wp.toFixed(1)}°`);
      if (d.gouge_px_pct > 0.25 || d.flagged) detailBits.push(`gouge ${d.gouge_px_pct}%`);
      if (rim != null && rim >= 8.0) detailBits.push(`rim ${rim.toFixed(0)}mm`);
      if (web > 0) detailBits.push(`${web} webbed`);
      const badgeText = d.flagged
        ? (detailBits.length ? detailBits.slice(0, 2).join(' · ') : `${d.gouge_px_pct}% · ${Math.round(d.largest_cluster_mm2)}mm²`)
        : (wp != null ? `Clean · ${wp.toFixed(1)}°` : 'Clean');
      const tip = [
        `Interior med ${d.interior_med_deg}°`,
        wp != null ? `worst 25mm patch ${wp.toFixed(1)}°` : null,
        `gouge ${d.gouge_px_pct}% (cluster ${d.largest_cluster_mm2} mm²)`,
        rim != null ? `rim run ${rim.toFixed(1)} mm` : null,
        `webbed pockets ${web}`,
        'click to inspect',
      ].filter(Boolean).join(' · ');
      return `
        <div class="region-item" data-jump-view="${vn}" title="${tip}">
          <span class="region-name"><span class="status-dot ${cls}"></span>${lbl}</span>
          <span class="badge ${cls}">${badgeText}</span>
        </div>
      `;
    }).join('');
    const hsBtn = (curStage?.hotspot_sheet || m.hotspot_sheet)
      ? `<button id="openHotspots360Btn" class="tool-btn" style="width:100%;margin-top:6px;">Inspect Top-6 360° Worst Hotspots</button>`
      : '';
    parts.push(`
      <div class="card">
        <h3>360° Surface Audit <span class="badge ${dmg360.passed ? 'ok' : 'bad'}" style="float:right">${dmg360.passed ? 'CLEAN' : `${(dmg360.failed_checks || []).length} FLAGGED`}</span></h3>
        <div class="region-list">${vRows}</div>
        ${hsBtn}
      </div>
    `);
  }

  // 3. Regional Surface Check (clean scannable dots — click to zoom BOTH panes!)
  const da = curStage?.detail_audit || m.detail_audit;
  if (da && da.regions) {
    const items = Object.entries(da.regions).map(([k, r]) => {
      const st = summarizeRegionStatus(r);
      const tip = `Relief retention ${r.relief_retention_ratio.toFixed(2)}x · correlation ${r.relief_corr.toFixed(2)} · sawtooth ${r.sawtooth_px_pct.toFixed(1)}% · click to zoom both panes`;
      return `
        <div class="region-item" data-focus-region="${k}" title="${tip}">
          <span class="region-name"><span class="status-dot ${st.cls}"></span>${r.label || k}</span>
          <span class="badge ${st.cls}">${st.text}</span>
        </div>
      `;
    }).join('');
    parts.push(`
      <div class="card">
        <h3>Regional Surface <small style="font-weight:400">(click to inspect)</small></h3>
        <div class="region-list">${items}</div>
      </div>
    `);
  }

  // 4. Technical Details (collapsed by default to keep the workspace clean & calm)
  const techParts = [];
  if (curStage?.delta_vs_prev_mm) {
    const dv = curStage.delta_vs_prev_mm;
    techParts.push(`
      <div>
        <div class="tech-subhead">Active Stage Movement</div>
        <div class="kv-grid">
          <span class="k">Median / p95</span><span class="v">${dv.median} / ${dv.p95} mm</span>
          <span class="k">Max / Vertices</span><span class="v">${dv.max} mm · ${dv.moved_vertices.toLocaleString()}</span>
        </div>
      </div>
    `);
  }
  const hsList = da?.top_hotspots || [];
  if (hsList.length > 0) {
    const hsRows = hsList.slice(0, 5).map((h) => `
      <span class="k">${h.zone}</span>
      <span class="v warn">${h.kind.replace(/_/g, ' ')} (${h.peak_val}${h.unit})</span>
    `).join('');
    techParts.push(`<div><div class="tech-subhead">Defect Hotspots</div><div class="kv-grid">${hsRows}</div></div>`);
  }
  const nyq = m.mesh_nyquist;
  if (nyq && nyq.regions) {
    const nyqRows = Object.entries(nyq.regions).map(([k, r]) => `
      <span class="k">${r.label || k}</span>
      <span class="v ${r.coarse_warning ? 'bad' : 'ok'}">${r.est_quad_edge_mm} mm</span>
    `).join('');
    techParts.push(`<div><div class="tech-subhead">Mesh Spacing (${(nyq.skin_vertex_count / 1000).toFixed(0)}k verts)</div><div class="kv-grid">${nyqRows}</div></div>`);
  }
  if (gt3d) {
    const order = [
      ['whole_body_skin', 'Whole Body'],
      ['face_hockey_mask', 'Face'],
      ['head', 'Head'],
      ['ears', 'Ears'],
      ['hands', 'Hands'],
      ['feet', 'Feet'],
      ['torso_and_limbs', 'Torso & Limbs'],
    ];
    const rows = order
      .filter(([k]) => gt3d[k])
      .map(([k, lbl]) => `<span class="k">${lbl}</span><span class="v ${fmtClass(gt3d[k].median_mm, 3.5, 7.0)}">${gt3d[k].median_mm} mm</span>`)
      .join('');
    techParts.push(`<div><div class="tech-subhead">Ground-Truth 3D Error</div><div class="kv-grid">${rows}</div></div>`);
  }
  if (dg) {
    techParts.push(`
      <div>
        <div class="tech-subhead">Mesh Health</div>
        <div class="kv-grid">
          <span class="k">Inverted triangles</span><span class="v ${dg.inverted_triangles === 0 ? 'ok' : 'bad'}">${dg.inverted_triangles}</span>
          <span class="k">Min normal dot</span><span class="v ${fmtClass(dg.min_normal_dot, 0.3, 0.0, true)}">${Number(dg.min_normal_dot).toFixed(3)}</span>
          <span class="k">Stretch (max / min)</span><span class="v">${Number(dg.max_stretch).toFixed(2)}× / ${Number(dg.min_stretch).toFixed(2)}×</span>
        </div>
      </div>
    `);
  }
  if (techParts.length > 0) {
    parts.push(`
      <details class="tech-details">
        <summary>Technical Details</summary>
        <div class="tech-inner">${techParts.join('')}</div>
      </details>
    `);
  }

  els.diagBody.innerHTML = parts.join('');

  // Wire interactive sidebar actions
  const errBtn = document.getElementById('toggleErrorOverlayBtn');
  if (errBtn) {
    errBtn.addEventListener('click', () => {
      state.sculptMode = state.sculptMode === 'error' ? 'clay' : 'error';
      applySculptMaterial();
    });
  }
  for (const tr of els.diagBody.querySelectorAll('tr[data-step-idx]')) {
    tr.addEventListener('click', () => selectStage(Number(tr.dataset.stepIdx)));
  }
  for (const el of els.diagBody.querySelectorAll('[data-focus-region]')) {
    el.addEventListener('click', () => focusBodyRegion(el.dataset.focusRegion));
  }
  for (const el of els.diagBody.querySelectorAll('[data-jump-view]')) {
    el.addEventListener('click', () => {
      const idx = (state.manifest?.views || []).findIndex((vv) => vv.view_name === el.dataset.jumpView);
      if (idx >= 0) selectView(idx);
    });
  }
  const hsBtn = document.getElementById('openHotspots360Btn');
  if (hsBtn) {
    hsBtn.addEventListener('click', () => {
      state.activeSheetTab = 'hotspots_360';
      els.sheetModal.hidden = false;
      renderSheetModal();
    });
  }
}

// ---------------------------------------------------------------------------
// GLB & Subject Loading
// ---------------------------------------------------------------------------
async function loadActiveGlb() {
  const m = state.manifest;
  if (!m) return;
  const stages = m.stages || [];
  const curStage = stages[state.stageIdx];
  const glbFile = hasPerStepGlbs() && curStage?.glb
    ? curStage.glb
    : (state.useL2 && m.sculpt_l2_glb ? m.sculpt_l2_glb : m.sculpt_glb);
  els.glStatus.textContent = `Loading ${glbFile}…`;

  if (state.sculptRoot) {
    scene.remove(state.sculptRoot);
    state.sculptRoot = null;
    state.sculptMeshes = [];
    state.origLockColors.clear();
    state.baseMorphData.clear();
  }

  const gltf = await loader.loadAsync(`${BASE_URL}/${state.subjectId}/${glbFile}`);
  state.sculptRoot = gltf.scene;
  state.sculptMeshes = [];
  state.morphKeys = [];

  const box = new THREE.Box3();
  const cachedMeshes = [];
  gltf.scene.traverse((obj) => {
    if (obj.isMesh) {
      if (!obj.geometry.attributes.normal) {
        obj.geometry.computeVertexNormals();
      }
      obj.castShadow = true;
      obj.receiveShadow = true;
      if (obj.geometry.attributes.color) {
        state.origLockColors.set(obj.uuid, new Float32Array(obj.geometry.attributes.color.array));
      }
      // Cache base positions & morph targets so we can evaluate true morphed normals on every step
      if (obj.morphTargetDictionary && obj.geometry.morphAttributes?.position) {
        const entries = Object.entries(obj.morphTargetDictionary).sort((a, b) => a[1] - b[1]);
        if (state.morphKeys.length === 0) {
          state.morphKeys = entries.map(([k]) => k);
        }
        const targets = new Map();
        for (const [k, idx] of entries) {
          const attr = obj.geometry.morphAttributes.position[idx];
          if (attr) targets.set(k, new Float32Array(attr.array));
        }
        state.baseMorphData.set(obj.uuid, {
          basePos: new Float32Array(obj.geometry.attributes.position.array),
          targets,
          relative: obj.geometry.morphTargetsRelative !== false,
        });
      }
      cachedMeshes.push({
        pos: new Float32Array(obj.geometry.attributes.position.array),
        norm: new Float32Array(obj.geometry.attributes.normal.array),
      });
      state.sculptMeshes.push(obj);
      box.expandByObject(obj);
    }
  });
  if (hasPerStepGlbs() && curStage?.glb) {
    state.stepGlbCache.set(curStage.glb, Promise.resolve(cachedMeshes));
  }
  if (!box.isEmpty()) {
    state.bbox = {
      minY: box.min.y,
      maxY: box.max.y,
      cx: 0.5 * (box.min.x + box.max.x),
      cz: 0.5 * (box.min.z + box.max.z),
    };
    updateKeyLight();
  }
  scene.add(gltf.scene);

  await applyStageMorphs();
  applySculptMaterial();
  updateGlStatus();
}

function updateSculptSelectorUI() {
  const ch = state.character;
  if (!ch) return;

  for (const btn of els.characterNav.querySelectorAll('button')) {
    btn.classList.toggle('active', btn.dataset.charId === ch.id);
  }

  els.sculptSelect.innerHTML = '';
  const mainOpt = document.createElement('option');
  mainOpt.value = ch.main.subject_id;
  mainOpt.textContent = `Main — ${ch.main.label}`;
  els.sculptSelect.appendChild(mainOpt);

  const exps = ch.experiments || [];
  if (exps.length > 0) {
    const grp = document.createElement('optgroup');
    grp.label = 'Experiments';
    for (const exp of exps) {
      const opt = document.createElement('option');
      opt.value = exp.subject_id;
      opt.textContent = `Experiment — ${exp.label}`;
      grp.appendChild(opt);
    }
    els.sculptSelect.appendChild(grp);
  }

  els.sculptSelect.value = state.subjectId;
  els.sculptKindBadge.textContent = state.isExperiment ? 'EXPERIMENT' : 'MAIN';
  els.sculptKindBadge.className = `badge ${state.isExperiment ? 'warn' : 'ok'}`;
  els.backToMainBtn.hidden = !state.isExperiment;
  document.body.classList.toggle('is-experiment', state.isExperiment);
}

async function selectCharacter(charId, explicitSubjectId = null) {
  const ch = state.characters.find((c) => c.id === charId) || state.characters[0];
  if (!ch) return;
  state.character = ch;
  const targetId = explicitSubjectId || ch.main.subject_id;
  if (targetId === ch.main.subject_id) {
    state.sculptEntry = ch.main;
    state.isExperiment = false;
  } else {
    const foundExp = (ch.experiments || []).find((e) => e.subject_id === targetId);
    state.sculptEntry = foundExp || ch.main;
    state.isExperiment = Boolean(foundExp);
  }
  state.subjectId = state.sculptEntry.subject_id;
  updateSculptSelectorUI();
  await loadSubject(state.subjectId);
}

async function loadSubject(subjectId) {
  state.subjectId = subjectId;
  state.useL2 = false;
  state.stepGlbCache.clear();
  state.stepLoadSeq++;
  els.l2Toggle.checked = false;
  els.glStatus.textContent = `Loading ${state.character?.name || subjectId}…`;

  const res = await fetch(`${BASE_URL}/${subjectId}/manifest.json`);
  if (!res.ok) {
    throw new Error(`Missing manifest for ${subjectId} (HTTP ${res.status})`);
  }
  const manifest = await res.json();
  state.manifest = manifest;
  state.viewIdx = 0;
  const stageCount = (manifest.stages || []).length;
  const defStage =
    typeof manifest.default_stage_idx === 'number'
      ? Math.max(0, Math.min(stageCount - 1, manifest.default_stage_idx))
      : Math.max(0, stageCount - 1);
  state.stageIdx = defStage;
  state.stageBlend = 1.0;
  els.stageBlend.value = '1';
  els.stageBlendOut.textContent = '100%';
  els.l2ToggleWrap.hidden = !manifest.sculpt_l2_glb;

  // Build concise Camera Angle Pills
  els.viewNav.innerHTML = '';
  manifest.views.forEach((v, i) => {
    const b = document.createElement('button');
    b.textContent = shortViewLabel(v);
    b.title = v.label || v.view_name;
    if (v.holdout) b.classList.add('holdout');
    if (i === state.viewIdx) b.classList.add('active');
    b.addEventListener('click', () => selectView(i));
    els.viewNav.appendChild(b);
  });

  // Show body region focus presets only on whole-body sculpts
  const isBody = manifest.scope === 'whole_body';
  els.focusLabel.hidden = !isBody;
  els.regionFocusBtns.hidden = !isBody;

  // Build concise Build Stage selector (cleanly distinct from Camera pills!)
  const stages = manifest.stages || [];
  els.stageGroup.hidden = stages.length <= 1;
  els.stageSelect.innerHTML = '';
  stages.forEach((s, i) => {
    const opt = document.createElement('option');
    opt.value = String(i);
    opt.textContent = `${i}/${stages.length - 1} · ${s.label.replace(/^\d+\.\s*/, '')}`;
    els.stageSelect.appendChild(opt);
  });
  els.stageSelect.value = String(state.stageIdx);

  if (state.gtRoot) {
    scene.remove(state.gtRoot);
    state.gtRoot = null;
  }

  await loadActiveGlb();

  if (manifest.ground_truth_glb) {
    els.gtToggleWrap.hidden = false;
    els.gtToggle.checked = state.showGt;
    loader.loadAsync(`${BASE_URL}/${subjectId}/${manifest.ground_truth_glb}`).then((gtGltf) => {
      if (state.subjectId !== subjectId) return;
      gtGltf.scene.traverse((obj) => {
        if (obj.isMesh) obj.material = gtMaterial;
      });
      gtGltf.scene.visible = state.showGt;
      state.gtRoot = gtGltf.scene;
      scene.add(gtGltf.scene);
    });
  } else {
    els.gtToggleWrap.hidden = true;
    state.showGt = false;
    els.gtToggle.checked = false;
  }

  updateReferencePane();
  snapCameraToCurrentView({ resetZoom: true });
  if (state.sculptMode === 'error' || state.sculptMode === 'normal') {
    refreshErrorMapUniforms();
  }
  renderDiagnostics();
  syncUrlState();
}

// ---------------------------------------------------------------------------
// Wire UI & Mac Trackpad Gesture Listeners (2D <-> 3D Synced)
// ---------------------------------------------------------------------------
els.refImage.addEventListener('load', () => {
  apply2DTransform();
});

els.refChannelTabs.addEventListener('click', (e) => {
  const btn = e.target.closest('button');
  if (!btn || btn.disabled) return;
  const prevSingle = isSingleViewRefChannel();
  state.refChannel = btn.dataset.channel;
  if (prevSingle !== isSingleViewRefChannel()) {
    state.ref2d = { zoom: 1.0, panU: 0.0, panV: 0.0 };
  }
  updateReferencePane();
  syncUrlState();
});

// Helper: cursor-anchored zoom & pan on the 2D Reference Pane
function zoom2DAt(clientX, clientY, factor) {
  const rect = els.refViewport.getBoundingClientRect();
  const mx = clientX - (rect.left + rect.width * 0.5);
  const my = clientY - (rect.top + rect.height * 0.5);
  const { fitW, fitH } = getRefImageFitSize();

  const useShared = state.syncEnabled && isSingleViewRefChannel();
  const target = useShared ? state : state.ref2d;
  const oldZoom = target.zoom;
  const newZoom = THREE.MathUtils.clamp(oldZoom * factor, MIN_ZOOM, MAX_ZOOM);
  if (Math.abs(newZoom - oldZoom) < 1e-6) return;

  // Image coordinate under cursor stays pinned
  const uCur = target.panU + mx / (fitW * oldZoom);
  const vCur = target.panV - my / (fitH * oldZoom);
  target.zoom = newZoom;
  target.panU = THREE.MathUtils.clamp(uCur - mx / (fitW * newZoom), -MAX_PAN, MAX_PAN);
  target.panV = THREE.MathUtils.clamp(vCur + my / (fitH * newZoom), -MAX_PAN, MAX_PAN);

  if (useShared) {
    syncBothViews();
  } else {
    apply2DTransform();
  }
}

function pan2DByPixels(dx, dy) {
  const { fitW, fitH } = getRefImageFitSize();
  const useShared = state.syncEnabled && isSingleViewRefChannel();
  const target = useShared ? state : state.ref2d;
  target.panU = THREE.MathUtils.clamp(target.panU + dx / (fitW * target.zoom), -MAX_PAN, MAX_PAN);
  target.panV = THREE.MathUtils.clamp(target.panV - dy / (fitH * target.zoom), -MAX_PAN, MAX_PAN);
  if (useShared) {
    syncBothViews();
  } else {
    apply2DTransform();
  }
}

// Mac trackpad pinch (ctrlKey/metaKey wheel) & two-finger pan (regular wheel) on 2D Reference
els.refViewport.addEventListener('wheel', (e) => {
  e.preventDefault();
  if (els.refImage.hidden) return;
  if (e.ctrlKey || e.metaKey) {
    const factor = THREE.MathUtils.clamp(Math.exp(-e.deltaY * 0.012), 0.72, 1.38);
    zoom2DAt(e.clientX, e.clientY, factor);
  } else {
    // Two-finger trackpad scroll pans naturally in X and Y
    pan2DByPixels(e.deltaX, e.deltaY);
  }
}, { passive: false });

// Safari native trackpad pinch gestures on 2D Reference
let refGestureLastScale = 1.0;
els.refViewport.addEventListener('gesturestart', (e) => {
  e.preventDefault();
  refGestureLastScale = e.scale || 1.0;
}, { passive: false });
els.refViewport.addEventListener('gesturechange', (e) => {
  e.preventDefault();
  const s = e.scale || 1.0;
  const factor = THREE.MathUtils.clamp(s / Math.max(0.01, refGestureLastScale), 0.72, 1.38);
  refGestureLastScale = s;
  zoom2DAt(e.clientX, e.clientY, factor);
}, { passive: false });
els.refViewport.addEventListener('gestureend', (e) => {
  e.preventDefault();
}, { passive: false });

// Left-click drag to pan on 2D Reference
let refDrag = null;
els.refViewport.addEventListener('pointerdown', (e) => {
  if (e.button !== 0 || els.refImage.hidden) return;
  refDrag = { x: e.clientX, y: e.clientY };
  els.refViewport.classList.add('dragging');
  els.refViewport.setPointerCapture(e.pointerId);
});
els.refViewport.addEventListener('pointermove', (e) => {
  if (!refDrag) return;
  const dx = e.clientX - refDrag.x;
  const dy = e.clientY - refDrag.y;
  refDrag.x = e.clientX;
  refDrag.y = e.clientY;
  // Dragging image right moves viewport center left
  pan2DByPixels(-dx, -dy);
});
function endRefDrag(e) {
  if (!refDrag) return;
  refDrag = null;
  els.refViewport.classList.remove('dragging');
  try { els.refViewport.releasePointerCapture(e.pointerId); } catch (_) {}
}
els.refViewport.addEventListener('pointerup', endRefDrag);
els.refViewport.addEventListener('pointercancel', endRefDrag);

els.refViewport.addEventListener('dblclick', () => {
  if (state.syncEnabled && isSingleViewRefChannel()) {
    resetViewFraming({ snapOrientation: true });
  } else {
    state.ref2d = { zoom: 1.0, panU: 0.0, panV: 0.0 };
    apply2DTransform();
  }
});

// Helper: cursor-anchored zoom & two-finger pan on 3D Sculpt Pane (synced 1:1 to 2D Reference!)
function getActiveCameraBasis() {
  activeCamera.updateMatrixWorld();
  const right = new THREE.Vector3().setFromMatrixColumn(activeCamera.matrixWorld, 0).normalize();
  const up = new THREE.Vector3().setFromMatrixColumn(activeCamera.matrixWorld, 1).normalize();
  return { right, up };
}

function zoom3DAt(clientX, clientY, factor) {
  const spec = state.camRef;
  if (!spec) return;
  const oldZoom = state.zoom;
  const newZoom = THREE.MathUtils.clamp(oldZoom * factor, MIN_ZOOM, MAX_ZOOM);
  const actualFactor = newZoom / Math.max(1e-6, oldZoom);
  if (Math.abs(actualFactor - 1.0) < 1e-6) return;

  const rect = els.glContainer.getBoundingClientRect();
  const fx = (clientX - (rect.left + rect.width * 0.5)) / Math.max(1, rect.width);
  const fy = -((clientY - (rect.top + rect.height * 0.5)) / Math.max(1, rect.height));
  const { viewW, viewH } = getGlViewWorldSize(oldZoom);
  const { right, up } = getActiveCameraBasis();

  // Shift target toward cursor world point so that exact point stays pinned under cursor
  const shiftWorld = new THREE.Vector3()
    .addScaledVector(right, fx * viewW * (1 - 1 / actualFactor))
    .addScaledVector(up, fy * viewH * (1 - 1 / actualFactor));

  state.zoom = newZoom;
  state.panU = THREE.MathUtils.clamp(state.panU + shiftWorld.dot(spec.right) / spec.refWorldW, -MAX_PAN, MAX_PAN);
  state.panV = THREE.MathUtils.clamp(state.panV + shiftWorld.dot(spec.up) / spec.refWorldH, -MAX_PAN, MAX_PAN);

  apply3DCameraFromShared({ snapOrientation: false });
  if (state.syncEnabled && isSingleViewRefChannel()) {
    apply2DTransform();
  } else {
    updateZoomReadouts();
  }
}

function pan3DByPixels(dx, dy) {
  const spec = state.camRef;
  if (!spec) return;
  const { gw, gh, viewW, viewH } = getGlViewWorldSize(state.zoom);
  const { right, up } = getActiveCameraBasis();
  // Natural scroll: deltaX > 0 moves camera right, deltaY > 0 moves camera down
  const shiftWorld = new THREE.Vector3()
    .addScaledVector(right, (dx / Math.max(1, gw)) * viewW)
    .addScaledVector(up, -(dy / Math.max(1, gh)) * viewH);

  state.panU = THREE.MathUtils.clamp(state.panU + shiftWorld.dot(spec.right) / spec.refWorldW, -MAX_PAN, MAX_PAN);
  state.panV = THREE.MathUtils.clamp(state.panV + shiftWorld.dot(spec.up) / spec.refWorldH, -MAX_PAN, MAX_PAN);

  apply3DCameraFromShared({ snapOrientation: false });
  if (state.syncEnabled && isSingleViewRefChannel()) {
    apply2DTransform();
  }
}

// Mac trackpad pinch (ctrlKey/metaKey wheel) & two-finger pan (regular wheel) on 3D Sculpt
els.glCanvas.addEventListener('wheel', (e) => {
  e.preventDefault();
  if (e.ctrlKey || e.metaKey) {
    const factor = THREE.MathUtils.clamp(Math.exp(-e.deltaY * 0.012), 0.72, 1.38);
    zoom3DAt(e.clientX, e.clientY, factor);
  } else {
    pan3DByPixels(e.deltaX, e.deltaY);
  }
}, { passive: false });

// Safari native trackpad pinch gestures on 3D Sculpt
let glGestureLastScale = 1.0;
els.glCanvas.addEventListener('gesturestart', (e) => {
  e.preventDefault();
  glGestureLastScale = e.scale || 1.0;
}, { passive: false });
els.glCanvas.addEventListener('gesturechange', (e) => {
  e.preventDefault();
  const s = e.scale || 1.0;
  const factor = THREE.MathUtils.clamp(s / Math.max(0.01, glGestureLastScale), 0.72, 1.38);
  glGestureLastScale = s;
  zoom3DAt(e.clientX, e.clientY, factor);
}, { passive: false });
els.glCanvas.addEventListener('gestureend', (e) => {
  e.preventDefault();
}, { passive: false });

els.glCanvas.addEventListener('dblclick', () => {
  resetViewFraming({ snapOrientation: true });
});

// When user right-drags / Shift-drags to pan in OrbitControls, mirror target offset back to 2D!
controls.addEventListener('change', () => {
  if (state.isApplyingSync || !state.camRef) return;
  const spec = state.camRef;
  const rel = controls.target.clone().sub(spec.baseTarget);
  const nextU = THREE.MathUtils.clamp(rel.dot(spec.right) / spec.refWorldW, -MAX_PAN, MAX_PAN);
  const nextV = THREE.MathUtils.clamp(rel.dot(spec.up) / spec.refWorldH, -MAX_PAN, MAX_PAN);
  if (Math.abs(nextU - state.panU) > 1e-4 || Math.abs(nextV - state.panV) > 1e-4) {
    state.panU = nextU;
    state.panV = nextV;
    if (state.syncEnabled && isSingleViewRefChannel()) {
      apply2DTransform();
    }
  }
});

els.sculptModeTabs.addEventListener('click', (e) => {
  const btn = e.target.closest('button');
  if (!btn) return;
  state.sculptMode = btn.dataset.mode;
  applySculptMaterial();
  syncUrlState();
});

els.prevStepBtn.addEventListener('click', () => selectStage(state.stageIdx - 1));
els.nextStepBtn.addEventListener('click', () => selectStage(state.stageIdx + 1));
els.stageSelect.addEventListener('change', () => selectStage(Number(els.stageSelect.value)));

els.openSheetsBtn.addEventListener('click', () => {
  renderSheetModal();
  els.sheetModal.hidden = false;
});
els.closeSheetBtn.addEventListener('click', () => {
  els.sheetModal.hidden = true;
});
els.sheetModal.addEventListener('click', (e) => {
  if (e.target === els.sheetModal) els.sheetModal.hidden = true;
});
els.sheetTabs.addEventListener('click', (e) => {
  const btn = e.target.closest('button');
  if (!btn || btn.disabled) return;
  state.activeSheetTab = btn.dataset.sheet;
  renderSheetModal();
});

els.stageBlend.addEventListener('input', () => {
  state.stageBlend = Number(els.stageBlend.value);
  els.stageBlendOut.textContent = `${Math.round(state.stageBlend * 100)}%`;
  applyStageMorphs();
});

els.autoAngleToggle.addEventListener('change', () => {
  state.autoFollowAngle = els.autoAngleToggle.checked;
});

els.snapCamBtn.addEventListener('click', () => snapCameraToCurrentView({ resetZoom: false }));

els.resetViewBtn.addEventListener('click', () => resetViewFraming({ snapOrientation: true }));

els.syncToggle.addEventListener('change', () => {
  state.syncEnabled = els.syncToggle.checked;
  if (state.syncEnabled) {
    syncBothViews({ snapOrientation: false });
  } else {
    state.ref2d = { zoom: state.zoom, panU: state.panU, panV: state.panV };
    updateZoomReadouts();
  }
});

els.regionFocusBtns.addEventListener('click', (e) => {
  const btn = e.target.closest('button[data-region]');
  if (!btn) return;
  focusBodyRegion(btn.dataset.region);
});

els.wireToggle.addEventListener('change', () => {
  state.wireframe = els.wireToggle.checked;
  applySculptMaterial();
});

els.l2Toggle.addEventListener('change', () => {
  state.useL2 = els.l2Toggle.checked;
  loadActiveGlb();
});

els.gtToggle.addEventListener('change', () => {
  state.showGt = els.gtToggle.checked;
  if (state.gtRoot) state.gtRoot.visible = state.showGt;
});

els.sculptSelect.addEventListener('change', () => {
  if (!state.character) return;
  selectCharacter(state.character.id, els.sculptSelect.value);
});

els.backToMainBtn.addEventListener('click', () => {
  if (!state.character) return;
  selectCharacter(state.character.id, state.character.main.subject_id);
});

els.lightAngle.addEventListener('input', updateKeyLight);

window.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && !els.sheetModal.hidden) {
    els.sheetModal.hidden = true;
    return;
  }
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;
  if (e.key === 'c' || e.key === 'C') snapCameraToCurrentView({ resetZoom: false });
  if (e.key === 'e' || e.key === 'E') {
    state.sculptMode = state.sculptMode === 'error' ? 'clay' : 'error';
    applySculptMaterial();
  }
  if (e.key === '0' || e.key === 'r' || e.key === 'R') resetViewFraming({ snapOrientation: true });
  if (e.key === '[') selectStage(state.stageIdx - 1);
  if (e.key === ']') selectStage(state.stageIdx + 1);
  if (e.key === '=' || e.key === '+') {
    const r = els.glContainer.getBoundingClientRect();
    zoom3DAt(r.left + r.width * 0.5, r.top + r.height * 0.5, 1.25);
  }
  if (e.key === '-' || e.key === '_') {
    const r = els.glContainer.getBoundingClientRect();
    zoom3DAt(r.left + r.width * 0.5, r.top + r.height * 0.5, 0.8);
  }
});

// ---------------------------------------------------------------------------
// Resize & Render Loop
// ---------------------------------------------------------------------------
function resize() {
  const rect = els.glContainer.getBoundingClientRect();
  const w = Math.max(1, Math.floor(rect.width));
  const h = Math.max(1, Math.floor(rect.height));
  renderer.setSize(w, h, false);
  if (state.camRef) {
    apply3DCameraFromShared({ snapOrientation: false });
  } else {
    perspCamera.aspect = w / h;
    perspCamera.updateProjectionMatrix();
  }
  apply2DTransform();
}
const ro = new ResizeObserver(resize);
ro.observe(els.glContainer);
ro.observe(els.refViewport);

function animate() {
  requestAnimationFrame(animate);
  controls.update();
  renderer.render(scene, activeCamera);
}
animate();

// ---------------------------------------------------------------------------
// Boot
// ---------------------------------------------------------------------------
function normalizeCharacters(idx) {
  if (Array.isArray(idx.characters) && idx.characters.length > 0) {
    return idx.characters;
  }
  // Fallback for legacy flat index.json format
  return (idx.subjects || []).map((s) => ({
    id: s.subject_id,
    name: s.title,
    main: {
      subject_id: s.subject_id,
      label: s.scope === 'whole_body' ? 'Full Body' : 'Head',
      scope: s.scope,
      manifest: s.manifest,
    },
    experiments: [],
  }));
}

async function boot() {
  try {
    const res = await fetch(`${BASE_URL}/index.json`);
    const idx = await res.json();
    state.characters = normalizeCharacters(idx);

    els.characterNav.innerHTML = '';
    for (const ch of state.characters) {
      const b = document.createElement('button');
      b.textContent = ch.name;
      b.dataset.charId = ch.id;
      b.addEventListener('click', () => selectCharacter(ch.id));
      els.characterNav.appendChild(b);
    }

    const params = new URLSearchParams(window.location.search);
    const wantedChar = params.get('character');
    const wantedSubject = params.get('subject');
    const wantedStage = params.get('stage');
    const wantedView = params.get('view');
    const wantedMode = params.get('mode');
    const wantedChannel = params.get('channel');

    if (wantedSubject) {
      const owner = state.characters.find(
        (c) =>
          c.main.subject_id === wantedSubject ||
          (c.experiments || []).some((e) => e.subject_id === wantedSubject)
      );
      if (owner) {
        await selectCharacter(owner.id, wantedSubject);
      } else {
        const firstId = wantedChar || state.characters[0]?.id;
        if (firstId) await selectCharacter(firstId);
      }
    } else {
      const firstId = wantedChar || state.characters[0]?.id;
      if (firstId) await selectCharacter(firstId);
    }

    // Apply deep-link overrides (stage, view, mode, channel) cleanly after subject loads
    if (state.manifest) {
      if (wantedStage != null && wantedStage !== '') {
        const stIdx = Number(wantedStage);
        if (Number.isInteger(stIdx) && stIdx >= 0 && stIdx < (state.manifest.stages || []).length) {
          selectStage(stIdx);
        }
      }
      if (wantedView) {
        const vIdx = (state.manifest.views || []).findIndex((v) => v.view_name === wantedView);
        if (vIdx >= 0) {
          selectView(vIdx);
        }
      }
      if (wantedChannel && ['photo', 'normal', 'depth', 'mask'].includes(wantedChannel)) {
        state.refChannel = wantedChannel;
        updateReferencePane();
      }
      if (wantedMode && ['clay', 'gloss', 'error', 'normal', 'depth', 'delta', 'lock'].includes(wantedMode)) {
        state.sculptMode = wantedMode;
        applySculptMaterial();
      }
      syncUrlState();
    }
  } catch (err) {
    els.glStatus.textContent = `Failed to load inspector index: ${err.message}`;
  }
}
boot();
