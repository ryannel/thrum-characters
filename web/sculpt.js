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
  stageGroup: document.getElementById('stageGroup'),
  stageNav: document.getElementById('stageNav'),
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
  sculptMode: 'clay', // clay | gloss | normal | depth | delta | lock
  stageIdx: 0,
  stageBlend: 1.0,
  autoFollowAngle: false,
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
const hemiLight = new THREE.HemisphereLight(0xdce6f0, 0x1e242c, 0.36);
scene.add(hemiLight);

const keyLight = new THREE.DirectionalLight(0xfff7ee, 2.55);
keyLight.castShadow = true;
keyLight.shadow.mapSize.set(2048, 2048);
keyLight.shadow.bias = -0.00018;
keyLight.shadow.normalBias = 0.0022;
keyLight.shadow.radius = 2.5;
scene.add(keyLight);
scene.add(keyLight.target);

const fillLight = new THREE.DirectionalLight(0xa8c4e0, 0.42);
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

const normalMaterial = new THREE.MeshNormalMaterial({
  flatShading: false,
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
    normal: normalMaterial,
    depth: depthMaterial,
    delta: vertexColorMaterial,
    lock: vertexColorMaterial,
  };
  const labelMap = {
    clay: 'Studio Clay',
    gloss: 'Gloss Chavant Clay',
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
  if (state.sculptMode === 'delta') {
    recomputeStageDeltaColors();
  } else if (state.sculptMode === 'lock') {
    applyLockMaskColors();
  }
  els.deltaLegend.hidden = state.sculptMode !== 'delta';
  els.lockLegend.hidden = state.sculptMode !== 'lock';
  els.glModeBadge.textContent = labelMap[state.sculptMode] || 'Clay';
  for (const btn of els.sculptModeTabs.querySelectorAll('button')) {
    btn.classList.toggle('active', btn.dataset.mode === state.sculptMode);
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
  const ch = { ...(view.channels || {}) };
  const curStage = getActiveStage();
  const vn = view.view_name;

  // Prefer the ACTIVE STEP's 6-panel plate & detail audit plate so stepping 0->1->2->3->4 updates left pane too!
  if (curStage && curStage.plates && vn && curStage.plates[vn]) {
    ch.plate = curStage.plates[vn];
  }
  if (curStage && curStage.detail_audit_plate) {
    ch.detail_audit = curStage.detail_audit_plate;
  }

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
  const srcLabel =
    state.refChannel === 'plate' || state.refChannel === 'detail_audit'
      ? (curStage ? curStage.label : state.refChannel)
      : (ch[srcKey] ? ch[srcKey].replace(/_/g, ' ') : state.refChannel);
  els.refSourceTag.textContent = srcLabel;
  els.refCaption.textContent = `${viewLabel}${view.holdout ? ' [Holdout]' : ''} · ${view.camera.width}×${view.camera.height} · ${view.camera.mode || view.camera.camera_mode} (az ${(view.camera.azimuth_deg || 0).toFixed(0)}°)`;
}

function fmtClass(val, goodMax, warnMax, invert = false) {
  if (val == null || Number.isNaN(val)) return '';
  if (invert) return val >= goodMax ? 'ok' : val >= warnMax ? 'warn' : 'bad';
  return val <= goodMax ? 'ok' : val <= warnMax ? 'warn' : 'bad';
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
  for (let i = 0; i < els.stageNav.children.length; i++) {
    els.stageNav.children[i].classList.toggle('active', i === state.stageIdx);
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
}

function selectView(idx) {
  state.viewIdx = idx;
  for (let i = 0; i < els.viewNav.children.length; i++) {
    els.viewNav.children[i].classList.toggle('active', i === state.viewIdx);
  }
  updateReferencePane();
  snapCameraToCurrentView({ resetZoom: true });
  renderDiagnostics();
}

// ---------------------------------------------------------------------------
// Step-by-Step Timeline & Diagnostics Sidebar
// ---------------------------------------------------------------------------
function renderDiagnostics() {
  const m = state.manifest;
  if (!m) return;
  const view = m.views[state.viewIdx];
  const vn = view?.view_name;
  const viewLabel = view?.label || vn || 'Angle';
  const d = view?.diagnostics;
  const dg = m.deformation_gate;
  const gt3d = m.ground_truth_3d_mm;
  const stages = m.stages || [];
  const curStage = stages[state.stageIdx];
  const prevStage = state.stageIdx > 0 ? stages[state.stageIdx - 1] : null;
  const lockStage = stages.length > 1 ? stages[1] : null;

  // Overall status badge
  const la = m.lock_audit;
  if (la && la.mode === 'sequential_perspective_lock') {
    els.overallStatus.textContent = la.lock_preserved
      ? `LOCK HELD (${la.front_normal_drift_deg >= 0 ? '+' : ''}${la.front_normal_drift_deg}°)`
      : `DRIFT ${la.front_normal_drift_deg}°`;
    els.overallStatus.className = `badge ${la.lock_preserved ? 'ok' : 'bad'}`;
  } else if (dg && dg.inverted_triangles === 0) {
    els.overallStatus.textContent = `0 INV · ${m.scope === 'whole_body' ? 'WHOLE BODY' : 'HEAD'}`;
    els.overallStatus.className = 'badge ok';
  }

  const parts = [];

  // 1. Step-by-Step Progression Timeline (instant visibility of WHEN anything went wrong!)
  if (stages.length > 1 && stages[0].per_view_metrics) {
    const fBase = lockStage?.per_view_metrics?.front;
    const rows = stages.map((st, idx) => {
      const fm = st.per_view_metrics?.front;
      const wm = st.per_view_metrics?.west;
      const bm = st.per_view_metrics?.back;
      const saw = st.detail_audit?.global_sawtooth_px_pct;
      const fTxt = fm ? `${fm.contour_med_mm.toFixed(1)}mm/${fm.normal_med_deg?.toFixed(1)}°` : '—';
      const wTxt = wm ? `${wm.normal_med_deg?.toFixed(1)}°` : '—';
      const bTxt = bm ? `${bm.normal_med_deg?.toFixed(1)}°` : '—';
      const sTxt = saw != null ? `${saw.toFixed(1)}%` : '—';
      return `
        <tr class="${idx === state.stageIdx ? 'active' : ''}" data-step-idx="${idx}">
          <td>${st.label}</td>
          <td>${fTxt}</td>
          <td>${wTxt}</td>
          <td>${bTxt}</td>
          <td>${sTxt}</td>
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
          <span>vs Step 1 Front Lock: ${dNorm >= 0 ? '+' : ''}${dNorm.toFixed(2)}° · IoU ${dIou >= 0 ? '+' : ''}${dIou.toFixed(3)}</span>
          <strong>${ok ? 'HELD' : 'DRIFT'}</strong>
        </div>
      `;
    }

    parts.push(`
      <div class="card">
        <h3>Step Progression (Click to Inspect)</h3>
        <table class="timeline-table">
          <thead>
            <tr><th>Step</th><th>Front</th><th>West</th><th>Back</th><th>Saw%</th></tr>
          </thead>
          <tbody>${rows}</tbody>
        </table>
        ${lockBanner}
      </div>
    `);
  }

  // 2. Active Step Summary
  if (curStage) {
    const dv = curStage.delta_vs_prev_mm;
    parts.push(`
      <div class="card">
        <h3>Active Step <span class="badge">${curStage.label}</span></h3>
        <div class="stage-note">${curStage.description || ''}</div>
        ${dv ? `
        <div class="kv-grid" style="margin-top:6px">
          <span class="k">Move vs prev (med)</span><span class="v">${dv.median} mm</span>
          <span class="k">p95 / Max move</span><span class="v">${dv.p95} / ${dv.max} mm</span>
          <span class="k">Vertices updated</span><span class="v">${dv.moved_vertices.toLocaleString()}</span>
        </div>` : ''}
      </div>
    `);
  }

  // 3. Active Angle Fit Metrics (Step-Aware!)
  const stepVm = curStage?.per_view_metrics?.[vn];
  const prevVm = prevStage?.per_view_metrics?.[vn];
  if (stepVm) {
    const dNorm = prevVm && prevVm.normal_med_deg != null && stepVm.normal_med_deg != null
      ? stepVm.normal_med_deg - prevVm.normal_med_deg
      : null;
    const dNormStr = dNorm != null ? ` (${dNorm >= 0 ? '+' : ''}${dNorm.toFixed(1)}°)` : '';
    parts.push(`
      <div class="card">
        <h3>Angle: ${viewLabel} <span class="badge ${stepVm.passed ? 'ok' : 'warn'}">${stepVm.passed ? 'PASS' : 'CHECK'}</span></h3>
        <div class="kv-grid">
          <span class="k">Silhouette IoU</span><span class="v ${fmtClass(stepVm.sil_iou, 0.92, 0.85, true)}">${stepVm.sil_iou?.toFixed(3) ?? '—'}</span>
          <span class="k">Contour med / p90</span><span class="v ${fmtClass(stepVm.contour_med_mm, 2.5, 4.5)}">${stepVm.contour_med_mm?.toFixed(2)} / ${stepVm.contour_p90_mm?.toFixed(1)} mm</span>
          <span class="k">Calibrated Normal</span><span class="v ${fmtClass(stepVm.normal_med_deg, 8.0, 14.0)}">${stepVm.normal_med_deg?.toFixed(2) ?? '—'}°${dNormStr}</span>
          ${stepVm.glr_shape_mm != null ? `
            <span class="k">Face GLR Shape</span><span class="v ${fmtClass(stepVm.glr_shape_mm, 2.2, 4.0)}">${stepVm.glr_shape_mm.toFixed(2)} mm</span>
          ` : ''}
        </div>
      </div>
    `);
  } else if (d) {
    const sil = d.silhouette || {};
    const norm = d.normal || {};
    const iou = sil.iou ?? sil.sil_iou;
    const cMed = sil.contour_median_mm ?? sil.contour_med_mm;
    const cP90 = sil.contour_p90_mm;
    parts.push(`
      <div class="card">
        <h3>Angle: ${viewLabel} <span class="badge ${d.passed ? 'ok' : 'warn'}">${d.passed ? 'PASS' : 'CHECK'}</span></h3>
        <div class="kv-grid">
          <span class="k">Silhouette IoU</span><span class="v ${fmtClass(iou, 0.90, 0.82, true)}">${iou?.toFixed(3) ?? '—'}</span>
          <span class="k">Contour med / p90</span><span class="v">${cMed?.toFixed(2) ?? '—'} / ${cP90?.toFixed(1) ?? '—'} mm</span>
          ${norm.calibrated_normal_deg != null ? `
            <span class="k">Calibrated Normal</span><span class="v ${fmtClass(norm.calibrated_normal_deg, 8.0, 14.0)}">${norm.calibrated_normal_deg.toFixed(2)}°</span>
          ` : ''}
        </div>
      </div>
    `);
  }

  // 4. Regional Body Relief & Sawtooth Audit (Step-Aware & Click-to-Focus!)
  const da = curStage?.detail_audit || m.detail_audit;
  if (da && da.regions) {
    const regRows = Object.entries(da.regions).map(([k, r]) => {
      const bad = (r.flags || []).length > 0;
      const retCls = r.relief_retention_ratio >= 0.65 && r.relief_corr >= 0.55 ? 'ok' : (r.relief_retention_ratio >= 0.5 ? 'warn' : 'bad');
      const sawCls = r.sawtooth_px_pct <= 1.2 ? 'ok' : (r.sawtooth_px_pct <= 2.5 ? 'warn' : 'bad');
      return `
        <span class="k clickable-row" data-focus-region="${k}" title="Click to focus 3D camera on ${r.label || k}">${r.label || k} ⌖</span>
        <span class="v ${bad ? 'bad' : retCls}">ret ${r.relief_retention_ratio.toFixed(2)}× · r=${r.relief_corr.toFixed(2)} · <span class="${sawCls}">saw ${r.sawtooth_px_pct.toFixed(1)}%</span></span>
      `;
    }).join('');
    parts.push(`
      <div class="card">
        <h3>Regional Relief &amp; Sawtooth <small style="font-weight:400">(click to zoom)</small></h3>
        <div class="kv-grid">${regRows}</div>
      </div>
    `);
    const hsList = da.top_hotspots || [];
    if (hsList.length > 0) {
      const hsRows = hsList.slice(0, 5).map((h) => `
        <span class="k">${h.zone}</span>
        <span class="v warn">${h.kind.replace(/_/g, ' ')} (${h.peak_val}${h.unit})</span>
      `).join('');
      parts.push(`
        <div class="card">
          <h3>Top Defect Hotspots</h3>
          <div class="kv-grid">${hsRows}</div>
        </div>
      `);
    }
  }

  // 5. Mesh Nyquist Resolution
  const nyq = m.mesh_nyquist;
  if (nyq && nyq.regions) {
    const nyqRows = Object.entries(nyq.regions).map(([k, r]) => `
      <span class="k">${r.label || k}</span>
      <span class="v ${r.coarse_warning ? 'bad' : 'ok'}">${r.est_quad_edge_mm} mm <small style="color:var(--muted)">(min ${r.min_resolvable_feature_mm}mm)</small></span>
    `).join('');
    parts.push(`
      <div class="card">
        <h3>Mesh Nyquist (${(nyq.skin_vertex_count / 1000).toFixed(0)}k verts)</h3>
        <div class="kv-grid">${nyqRows}</div>
      </div>
    `);
  }

  // 6. Ground Truth 3D & Deformation Gate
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
      .map(([k, lbl]) => {
        const r = gt3d[k];
        return `<span class="k">${lbl}</span><span class="v ${fmtClass(r.median_mm, 3.5, 7.0)}">${r.median_mm} mm</span>`;
      })
      .join('');
    parts.push(`<div class="card"><h3>Exact 3D Ground-Truth Error</h3><div class="kv-grid">${rows}</div></div>`);
  }

  if (dg) {
    parts.push(`
      <div class="card">
        <h3>Mesh Health</h3>
        <div class="kv-grid">
          <span class="k">Inverted triangles</span><span class="v ${dg.inverted_triangles === 0 ? 'ok' : 'bad'}">${dg.inverted_triangles}</span>
          <span class="k">Min normal dot</span><span class="v ${fmtClass(dg.min_normal_dot, 0.3, 0.0, true)}">${Number(dg.min_normal_dot).toFixed(3)}</span>
          <span class="k">Max / Min stretch</span><span class="v">${Number(dg.max_stretch).toFixed(2)}× / ${Number(dg.min_stretch).toFixed(2)}×</span>
        </div>
      </div>
    `);
  }

  els.diagBody.innerHTML = parts.join('');

  // Wire clickable timeline rows & region zoom links
  for (const tr of els.diagBody.querySelectorAll('tr[data-step-idx]')) {
    tr.addEventListener('click', () => selectStage(Number(tr.dataset.stepIdx)));
  }
  for (const el of els.diagBody.querySelectorAll('[data-focus-region]')) {
    el.addEventListener('click', () => focusBodyRegion(el.dataset.focusRegion));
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
  const manifest = await res.json();
  state.manifest = manifest;
  state.viewIdx = 0;
  state.stageIdx = Math.max(0, (manifest.stages || []).length - 1);
  state.stageBlend = 1.0;
  els.stageBlend.value = '1';
  els.stageBlendOut.textContent = '100%';
  els.l2ToggleWrap.hidden = !manifest.sculpt_l2_glb;

  // Build View Pills
  els.viewNav.innerHTML = '';
  manifest.views.forEach((v, i) => {
    const b = document.createElement('button');
    b.textContent = v.label || v.view_name;
    if (v.holdout) b.classList.add('holdout');
    if (i === state.viewIdx) b.classList.add('active');
    b.addEventListener('click', () => selectView(i));
    els.viewNav.appendChild(b);
  });

  // Build Stage Pills (hide step bar cleanly for single-stage sculpts)
  const stages = manifest.stages || [];
  els.stageGroup.hidden = stages.length <= 1;
  els.stageNav.innerHTML = '';
  stages.forEach((s, i) => {
    const b = document.createElement('button');
    b.textContent = s.label;
    b.title = s.description || '';
    if (i === state.stageIdx) b.classList.add('active');
    b.addEventListener('click', () => selectStage(i));
    els.stageNav.appendChild(b);
  });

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
  renderDiagnostics();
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
});

els.prevStepBtn.addEventListener('click', () => selectStage(state.stageIdx - 1));
els.nextStepBtn.addEventListener('click', () => selectStage(state.stageIdx + 1));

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
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT') return;
  if (e.key === 'c' || e.key === 'C') snapCameraToCurrentView({ resetZoom: false });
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
    if (wantedSubject) {
      const owner = state.characters.find(
        (c) =>
          c.main.subject_id === wantedSubject ||
          (c.experiments || []).some((e) => e.subject_id === wantedSubject)
      );
      if (owner) {
        await selectCharacter(owner.id, wantedSubject);
        return;
      }
    }
    const firstId = wantedChar || state.characters[0]?.id;
    if (firstId) {
      await selectCharacter(firstId);
    }
  } catch (err) {
    els.glStatus.textContent = `Failed to load inspector index: ${err.message}`;
  }
}
boot();
