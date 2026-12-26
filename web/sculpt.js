import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

const BASE_URL = '/sculpt-inspector';

const els = {
  subjectNav: document.getElementById('subjectNav'),
  viewNav: document.getElementById('viewNav'),
  stageNav: document.getElementById('stageNav'),
  stageBlend: document.getElementById('stageBlend'),
  stageBlendOut: document.getElementById('stageBlendOut'),
  stageDeltaBadge: document.getElementById('stageDeltaBadge'),
  refChannelTabs: document.getElementById('refChannelTabs'),
  refImage: document.getElementById('refImage'),
  refEmpty: document.getElementById('refEmpty'),
  refSourceTag: document.getElementById('refSourceTag'),
  refCaption: document.getElementById('refCaption'),
  sculptModeTabs: document.getElementById('sculptModeTabs'),
  glModeBadge: document.getElementById('glModeBadge'),
  glContainer: document.getElementById('glContainer'),
  glCanvas: document.getElementById('glCanvas'),
  glStatus: document.getElementById('glStatus'),
  deltaLegend: document.getElementById('deltaLegend'),
  snapCamBtn: document.getElementById('snapCamBtn'),
  wireToggle: document.getElementById('wireToggle'),
  gtToggleWrap: document.getElementById('gtToggleWrap'),
  gtToggle: document.getElementById('gtToggle'),
  lightAngle: document.getElementById('lightAngle'),
  overallStatus: document.getElementById('overallStatus'),
  diagBody: document.getElementById('diagBody'),
};

const state = {
  index: null,
  manifest: null,
  subjectId: null,
  viewIdx: 0,
  refChannel: 'photo',
  sculptMode: 'clay', // clay | normal | depth | delta
  stageIdx: 0,
  stageBlend: 1.0,
  wireframe: false,
  showGt: false,
  sculptRoot: null,
  sculptMeshes: [],
  gtRoot: null,
  morphKeys: [],
};

// ---------------------------------------------------------------------------
// Three.js Scene & Shaders (Clay, Camera-Space Normals, Linear Depth, Delta mm)
// ---------------------------------------------------------------------------
const renderer = new THREE.WebGLRenderer({ canvas: els.glCanvas, antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.05;

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x1b2128);

const camera = new THREE.PerspectiveCamera(26, 1, 0.05, 50);
camera.position.set(0, 1.55, 0.85);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.minDistance = 0.22;
controls.maxDistance = 8.0;

// Three-point studio clay lighting (key light rotates with slider!)
const hemiLight = new THREE.HemisphereLight(0xd8e2ec, 0x262c34, 0.65);
scene.add(hemiLight);
const keyLight = new THREE.DirectionalLight(0xfff8f0, 2.2);
scene.add(keyLight);
const fillLight = new THREE.DirectionalLight(0xb8d0ee, 0.75);
fillLight.position.set(-2.5, 1.5, 1.8);
scene.add(fillLight);
const rimLight = new THREE.DirectionalLight(0xeef6ff, 0.9);
rimLight.position.set(0.0, 2.2, -3.0);
scene.add(rimLight);

function updateKeyLight() {
  const deg = Number(els.lightAngle.value);
  const rad = (deg * Math.PI) / 180;
  const r = 3.0;
  keyLight.position.set(Math.sin(rad) * r, 2.1, Math.cos(rad) * r);
}
updateKeyLight();

// Custom ShaderMaterials that support morphTargets cleanly!
const clayMaterial = new THREE.MeshStandardMaterial({
  color: 0xb6aea6,
  roughness: 0.56,
  metalness: 0.02,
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

const deltaMaterial = new THREE.MeshStandardMaterial({
  vertexColors: true,
  roughness: 0.52,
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
  // 0 mm -> slate (#27323f), 2.5 -> cyan, 6 -> green, 9 -> gold, 12+ -> crimson
  const t = Math.min(1.0, Math.max(0.0, mm / 12.0));
  const stops = [
    [0.00, [0.15, 0.20, 0.25]],
    [0.22, [0.14, 0.62, 0.78]],
    [0.50, [0.35, 0.84, 0.55]],
    [0.75, [0.96, 0.77, 0.19]],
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

function getStagePositions(geom, stageKey) {
  const baseAttr = geom.attributes.position;
  const n = baseAttr.count;
  const out = new Float32Array(n * 3);
  for (let i = 0; i < n * 3; i++) out[i] = baseAttr.array[i];
  if (stageKey === 'template') return out;
  const morphIdx = state.morphKeys.indexOf(stageKey);
  if (morphIdx >= 0 && geom.morphAttributes.position && geom.morphAttributes.position[morphIdx]) {
    const mArr = geom.morphAttributes.position[morphIdx].array;
    const isRel = geom.morphTargetsRelative !== false;
    for (let i = 0; i < n * 3; i++) {
      out[i] = isRel ? out[i] + mArr[i] : mArr[i];
    }
  }
  return out;
}

function recomputeStageDeltaColors() {
  if (!state.manifest || state.sculptMeshes.length === 0) return;
  const stages = state.manifest.stages || [];
  const curStage = stages[state.stageIdx];
  const prevStage = stages[Math.max(0, state.stageIdx - 1)];
  if (!curStage) return;

  for (const mesh of state.sculptMeshes) {
    const geom = mesh.geometry;
    const n = geom.attributes.position.count;
    const curPos = getStagePositions(geom, curStage.key);
    const prevPos = getStagePositions(geom, prevStage.key);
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

function applyStageMorphs() {
  if (!state.manifest || state.sculptMeshes.length === 0) return;
  const stages = state.manifest.stages || [];
  const curStage = stages[state.stageIdx];
  const prevStage = stages[Math.max(0, state.stageIdx - 1)];
  if (!curStage) return;

  const wCur = state.stageBlend;
  const wPrev = 1.0 - state.stageBlend;

  for (const mesh of state.sculptMeshes) {
    if (!mesh.morphTargetInfluences || !mesh.morphTargetDictionary) continue;
    mesh.morphTargetInfluences.fill(0);
    if (curStage.key !== 'template' && curStage.key in mesh.morphTargetDictionary) {
      mesh.morphTargetInfluences[mesh.morphTargetDictionary[curStage.key]] = wCur;
    }
    if (state.stageIdx > 0 && prevStage.key !== 'template' && prevStage.key in mesh.morphTargetDictionary) {
      if (prevStage.key === curStage.key) {
        mesh.morphTargetInfluences[mesh.morphTargetDictionary[curStage.key]] = 1.0;
      } else {
        mesh.morphTargetInfluences[mesh.morphTargetDictionary[prevStage.key]] = wPrev;
      }
    }
  }

  if (state.sculptMode === 'delta') {
    recomputeStageDeltaColors();
  }

  // Update stage delta summary badge
  const d = curStage.delta_vs_prev_mm;
  if (d) {
    els.stageDeltaBadge.textContent = `Δ vs prev: med ${d.median} mm · p95 ${d.p95} mm · max ${d.max} mm`;
    els.stageDeltaBadge.className = 'badge';
  } else {
    els.stageDeltaBadge.textContent = 'Canonical Template (0 mm)';
    els.stageDeltaBadge.className = 'badge muted';
  }
}

function applySculptMaterial() {
  const matMap = {
    clay: clayMaterial,
    normal: normalMaterial,
    depth: depthMaterial,
    delta: deltaMaterial,
  };
  const labelMap = {
    clay: 'Clay',
    normal: 'Camera Normals',
    depth: 'Linear Z-Depth',
    delta: 'Stage Δ Heatmap (mm)',
  };
  const mat = matMap[state.sculptMode] || clayMaterial;
  mat.wireframe = state.wireframe;
  for (const m of state.sculptMeshes) {
    m.material = mat;
  }
  if (state.sculptMode === 'delta') {
    recomputeStageDeltaColors();
  }
  els.deltaLegend.hidden = state.sculptMode !== 'delta';
  els.glModeBadge.textContent = labelMap[state.sculptMode] || 'Clay';
  for (const btn of els.sculptModeTabs.querySelectorAll('button')) {
    btn.classList.toggle('active', btn.dataset.mode === state.sculptMode);
  }
}

function snapCameraToCurrentView() {
  if (!state.manifest) return;
  const view = state.manifest.views[state.viewIdx];
  if (!view || !view.camera) return;
  const c = view.camera;
  const [tx, ty, tz] = c.target_gltf_m;
  const az = (c.azimuth_deg * Math.PI) / 180;
  const el = (c.elevation_deg * Math.PI) / 180;
  const dist = c.distance_m;

  // Match Blender -> glTF Y-up orbit convention:
  // az=0 -> +Z (front), az=+90 -> +X (subject's left), el>0 -> +Y
  const dx = Math.sin(az) * Math.cos(el) * dist;
  const dy = Math.sin(el) * dist;
  const dz = Math.cos(az) * Math.cos(el) * dist;

  // Match Blender HORIZONTAL sensor_width = 36 mm focal length -> vertical FOV using the
  // reference image's own aspect ratio so head-to-toe framing NEVER clips vertically on wide monitors!
  const rect = els.glContainer.getBoundingClientRect();
  const glAspect = Math.max(0.2, rect.width / Math.max(1, rect.height));
  const refAspect = Math.max(0.2, (c.width || 384) / Math.max(1, c.height || 576));
  const hfov = 2 * Math.atan(18.0 / Math.max(10.0, c.focal_mm));
  const vfov = 2 * Math.atan(Math.tan(hfov * 0.5) / refAspect);
  camera.fov = THREE.MathUtils.clamp((vfov * 180) / Math.PI, 14, 65);
  camera.aspect = glAspect;
  camera.updateProjectionMatrix();

  controls.target.set(tx, ty, tz);
  camera.position.set(tx + dx, ty + dy, tz + dz);
  controls.update();

  // Calibrate depth shader range around camera distance
  const span = dist < 1.3 ? 0.22 : 0.55;
  depthUniforms.uNear.value = Math.max(0.08, dist - span);
  depthUniforms.uFar.value = dist + span;
}

// ---------------------------------------------------------------------------
// Reference Pane & Diagnostics Rendering
// ---------------------------------------------------------------------------
function updateReferencePane() {
  if (!state.manifest) return;
  const view = state.manifest.views[state.viewIdx];
  if (!view) return;
  const ch = view.channels || {};

  // Update available tab buttons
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

  const srcKey = `${state.refChannel}_source`;
  const srcLabel = ch[srcKey] ? ch[srcKey].replace(/_/g, ' ') : state.refChannel;
  els.refSourceTag.textContent = srcLabel;
  els.refCaption.textContent = `${view.label}${view.holdout ? ' [Unseen Holdout]' : ''} · ${view.camera.width}×${view.camera.height} · cam ${view.camera.mode} (az ${view.camera.azimuth_deg.toFixed(1)}°, el ${view.camera.elevation_deg.toFixed(1)}°)`;
}

function fmtClass(val, goodMax, warnMax, invert = false) {
  if (val == null || Number.isNaN(val)) return '';
  if (invert) return val >= goodMax ? 'ok' : val >= warnMax ? 'warn' : 'bad';
  return val <= goodMax ? 'ok' : val <= warnMax ? 'warn' : 'bad';
}

function renderDiagnostics() {
  const m = state.manifest;
  if (!m) return;
  const view = m.views[state.viewIdx];
  const d = view?.diagnostics;
  const dg = m.deformation_gate;
  const gt3d = m.ground_truth_3d_mm;
  const curStage = (m.stages || [])[state.stageIdx];

  // Overall badge
  if (dg && dg.inverted_triangles === 0) {
    els.overallStatus.textContent = `0 INV · ${m.scope === 'whole_body' ? 'WHOLE BODY' : 'HEAD'}`;
    els.overallStatus.className = 'badge ok';
  } else if (dg) {
    els.overallStatus.textContent = `${dg.inverted_triangles} INV`;
    els.overallStatus.className = 'badge bad';
  }

  const parts = [];

  // 1. Current Stage Summary
  if (curStage) {
    const dv = curStage.delta_vs_prev_mm;
    parts.push(`
      <div class="card">
        <h3>Active Stage <span class="badge">${curStage.label}</span></h3>
        <div class="stage-note">${curStage.description}</div>
        ${dv ? `
        <div class="kv-grid" style="margin-top:6px">
          <span class="k">Median move vs prev</span><span class="v">${dv.median} mm</span>
          <span class="k">p95 / Max move</span><span class="v">${dv.p95} / ${dv.max} mm</span>
          <span class="k">Vertices refined</span><span class="v">${dv.moved_vertices.toLocaleString()}</span>
        </div>` : ''}
      </div>
    `);
  }

  // 2. Active Angle 2D Likeness & Silhouette Metrics
  if (d) {
    const sil = d.silhouette || {};
    const lm = d.landmarks || {};
    const ear = d.ear || {};
    parts.push(`
      <div class="card">
        <h3>Angle: ${view.label} <span class="badge ${d.passed ? 'ok' : 'warn'}">${d.passed ? 'PASS' : 'CHECK'}</span></h3>
        <div class="kv-grid">
          <span class="k">Silhouette IoU</span><span class="v ${fmtClass(sil.iou, 0.90, 0.82, true)}">${sil.iou?.toFixed(3) ?? '—'}</span>
          <span class="k">Contour median</span><span class="v">${sil.contour_median_pct_h?.toFixed(2) ?? '—'}%H (${sil.contour_median_mm?.toFixed(1) ?? '—'} mm)</span>
          <span class="k">Contour p90</span><span class="v ${fmtClass(sil.contour_p90_pct_h, 3.5, 5.0)}">${sil.contour_p90_pct_h?.toFixed(2) ?? '—'}%H (${sil.contour_p90_mm?.toFixed(1) ?? '—'} mm)</span>
          ${lm.detected ? `
            <span class="k">GLR729 median</span><span class="v ${fmtClass(lm.overall_shape_median_mm, 2.4, 3.5)}">${lm.overall_shape_median_mm?.toFixed(2)} mm</span>
            <span class="k">GLR729 p90</span><span class="v ${fmtClass(lm.overall_shape_p90_mm, 5.2, 7.5)}">${lm.overall_shape_p90_mm?.toFixed(2)} mm</span>
          ` : ''}
          ${ear.glr_ear_shape_median_mm != null ? `
            <span class="k">Ear 30-pt median</span><span class="v ${fmtClass(ear.glr_ear_shape_median_mm, 3.8, 6.0)}">${ear.glr_ear_shape_median_mm.toFixed(2)} mm</span>
          ` : ''}
          ${ear.profile_ear_relief_ratio != null ? `
            <span class="k">Profile ear relief</span><span class="v ${fmtClass(ear.profile_ear_relief_ratio, 0.50, 0.35, true)}">${ear.profile_ear_relief_ratio.toFixed(3)}</span>
          ` : ''}
          <span class="k">Camera solved</span><span class="v">${view.camera.azimuth_deg.toFixed(1)}° / ${view.camera.elevation_deg.toFixed(1)}°</span>
        </div>
      </div>
    `);

    // Signed Anatomical Biases (mm)
    if (lm.detected && lm.proportion_biases_mm) {
      const biasRows = Object.entries(lm.proportion_biases_mm).map(([k, v]) => {
        const label = k.replace(/_delta_mm$/, '').replace(/_/g, ' ');
        const clamped = Math.max(-15, Math.min(15, Number(v)));
        const pct = (Math.abs(clamped) / 15) * 50;
        const left = clamped >= 0 ? 50 : 50 - pct;
        const col = Math.abs(v) <= 2.5 ? 'var(--ok)' : Math.abs(v) <= 6.0 ? 'var(--warn)' : 'var(--bad)';
        return `
          <div class="bias-row">
            <span class="name">${label}</span>
            <div class="bias-track"><div class="bias-fill" style="left:${left}%;width:${pct}%;background:${col}"></div></div>
            <span class="bias-val">${v >= 0 ? '+' : ''}${Number(v).toFixed(1)}</span>
          </div>
        `;
      }).join('');
      parts.push(`<div class="card"><h3>Facial Proportion Biases (mm)</h3>${biasRows}</div>`);
    }
  } else {
    parts.push(`
      <div class="card">
        <h3>Angle: ${view.label}</h3>
        <div class="kv-grid">
          <span class="k">Camera mode</span><span class="v">${view.camera.mode}</span>
          <span class="k">Azimuth / Elev</span><span class="v">${view.camera.azimuth_deg.toFixed(1)}° / ${view.camera.elevation_deg.toFixed(1)}°</span>
          <span class="k">Distance / Lens</span><span class="v">${view.camera.distance_m.toFixed(3)} m / ${view.camera.focal_mm.toFixed(0)} mm</span>
        </div>
      </div>
    `);
  }

  // 3. Exact 3D Ground-Truth Error (for known-geometry controls)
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
        return `<span class="k">${lbl}</span><span class="v ${fmtClass(r.median_mm, 3.5, 7.0)}">${r.median_mm} mm <small style="color:var(--muted)">(p90 ${r.p90_mm})</small></span>`;
      })
      .join('');
    parts.push(`<div class="card"><h3>Exact 3D Ground-Truth Error</h3><div class="kv-grid">${rows}</div></div>`);
  }

  // 4. Regional Body Detail, Sawtooth & Hotspot Audit (whole_body & head)
  const da = state.manifest.detail_audit;
  if (da && da.regions) {
    const regRows = Object.entries(da.regions).map(([k, r]) => {
      const bad = (r.flags || []).length > 0;
      const retCls = r.relief_retention_ratio >= 0.65 && r.relief_corr >= 0.55 ? 'ok' : (r.relief_retention_ratio >= 0.5 ? 'warn' : 'bad');
      const sawCls = r.sawtooth_px_pct <= 1.2 ? 'ok' : (r.sawtooth_px_pct <= 3.0 ? 'warn' : 'bad');
      return `
        <span class="k">${r.label || k}</span>
        <span class="v ${bad ? 'bad' : retCls}">ret ${r.relief_retention_ratio.toFixed(2)}× · r=${r.relief_corr.toFixed(2)} · <span class="${sawCls}">saw ${r.sawtooth_px_pct.toFixed(1)}%</span></span>
      `;
    }).join('');
    parts.push(`
      <div class="card">
        <h3>Regional Relief &amp; Sawtooth Audit</h3>
        <div class="kv-grid">${regRows}</div>
      </div>
    `);
    if (da.top_hotspots && da.top_hotspots.length > 0) {
      const hsRows = da.top_hotspots.slice(0, 5).map((h) => `
        <span class="k">${h.zone}</span>
        <span class="v warn">${h.kind.replace(/_/g, ' ')} (${h.peak_val}${h.unit}, ${h.area_mm2}mm²)</span>
      `).join('');
      parts.push(`
        <div class="card">
          <h3>Top Defect Hotspots</h3>
          <div class="kv-grid">${hsRows}</div>
        </div>
      `);
    }
  }

  // 4b. Mesh Nyquist Resolution by Region
  const nyq = state.manifest.mesh_nyquist;
  if (nyq && nyq.regions) {
    const nyqRows = Object.entries(nyq.regions).map(([k, r]) => `
      <span class="k">${r.label || k}</span>
      <span class="v ${r.coarse_warning ? 'bad' : 'ok'}">${r.est_quad_edge_mm} mm <small style="color:var(--muted)">(min feat ${r.min_resolvable_feature_mm}mm)</small></span>
    `).join('');
    parts.push(`
      <div class="card">
        <h3>Mesh Nyquist Resolution (${(nyq.skin_vertex_count / 1000).toFixed(0)}k verts)</h3>
        <div class="kv-grid">${nyqRows}</div>
      </div>
    `);
  }

  // 5. Mesh Deformation Gate
  if (dg) {
    parts.push(`
      <div class="card">
        <h3>Mesh Health (Deformation Gate)</h3>
        <div class="kv-grid">
          <span class="k">Inverted triangles</span><span class="v ${dg.inverted_triangles === 0 ? 'ok' : 'bad'}">${dg.inverted_triangles}</span>
          <span class="k">Min normal dot</span><span class="v ${fmtClass(dg.min_normal_dot, 0.3, 0.0, true)}">${dg.min_normal_dot}</span>
          <span class="k">Max / Min stretch</span><span class="v">${dg.max_stretch} / ${dg.min_stretch}</span>
        </div>
      </div>
    `);
  }

  els.diagBody.innerHTML = parts.join('');
}

// ---------------------------------------------------------------------------
// Subject Loading
// ---------------------------------------------------------------------------
async function loadSubject(subjectId) {
  state.subjectId = subjectId;
  els.glStatus.textContent = `Loading ${subjectId}…`;

  for (const btn of els.subjectNav.querySelectorAll('button')) {
    btn.classList.toggle('active', btn.dataset.id === subjectId);
  }

  const res = await fetch(`${BASE_URL}/${subjectId}/manifest.json`);
  const manifest = await res.json();
  state.manifest = manifest;
  state.viewIdx = 0;
  state.stageIdx = Math.max(0, (manifest.stages || []).length - 1);
  state.stageBlend = 1.0;
  els.stageBlend.value = '1';
  els.stageBlendOut.textContent = '100%';

  // Build View Pills
  els.viewNav.innerHTML = '';
  manifest.views.forEach((v, i) => {
    const b = document.createElement('button');
    b.textContent = v.label;
    if (v.holdout) b.classList.add('holdout');
    if (i === state.viewIdx) b.classList.add('active');
    b.addEventListener('click', () => {
      state.viewIdx = i;
      for (const el of els.viewNav.querySelectorAll('button')) el.classList.remove('active');
      b.classList.add('active');
      updateReferencePane();
      snapCameraToCurrentView();
      renderDiagnostics();
    });
    els.viewNav.appendChild(b);
  });

  // Build Stage Pills
  els.stageNav.innerHTML = '';
  (manifest.stages || []).forEach((s, i) => {
    const b = document.createElement('button');
    b.textContent = s.label;
    b.title = s.description;
    if (i === state.stageIdx) b.classList.add('active');
    b.addEventListener('click', () => {
      state.stageIdx = i;
      state.stageBlend = 1.0;
      els.stageBlend.value = '1';
      els.stageBlendOut.textContent = '100%';
      for (const el of els.stageNav.querySelectorAll('button')) el.classList.remove('active');
      b.classList.add('active');
      applyStageMorphs();
      renderDiagnostics();
    });
    els.stageNav.appendChild(b);
  });

  // Clear previous meshes
  if (state.sculptRoot) {
    scene.remove(state.sculptRoot);
    state.sculptRoot = null;
    state.sculptMeshes = [];
  }
  if (state.gtRoot) {
    scene.remove(state.gtRoot);
    state.gtRoot = null;
  }

  // Load multi-stage sculpt GLB
  const gltf = await loader.loadAsync(`${BASE_URL}/${subjectId}/${manifest.sculpt_glb}`);
  state.sculptRoot = gltf.scene;
  state.sculptMeshes = [];
  state.morphKeys = [];
  gltf.scene.traverse((obj) => {
    if (obj.isMesh) {
      obj.geometry.computeVertexNormals();
      state.sculptMeshes.push(obj);
      if (obj.morphTargetDictionary && state.morphKeys.length === 0) {
        const entries = Object.entries(obj.morphTargetDictionary).sort((a, b) => a[1] - b[1]);
        state.morphKeys = entries.map(([k]) => k);
      }
    }
  });
  scene.add(gltf.scene);

  // Optional ground truth ghost GLB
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

  applyStageMorphs();
  applySculptMaterial();
  updateReferencePane();
  snapCameraToCurrentView();
  renderDiagnostics();
  els.glStatus.textContent = `${manifest.title} · Drag to orbit · Scroll to zoom · C to snap`;
}

// ---------------------------------------------------------------------------
// Wire UI Event Listeners
// ---------------------------------------------------------------------------
els.refChannelTabs.addEventListener('click', (e) => {
  const btn = e.target.closest('button');
  if (!btn || btn.disabled) return;
  state.refChannel = btn.dataset.channel;
  updateReferencePane();
});

els.sculptModeTabs.addEventListener('click', (e) => {
  const btn = e.target.closest('button');
  if (!btn) return;
  state.sculptMode = btn.dataset.mode;
  applySculptMaterial();
});

els.stageBlend.addEventListener('input', () => {
  state.stageBlend = Number(els.stageBlend.value);
  els.stageBlendOut.textContent = `${Math.round(state.stageBlend * 100)}%`;
  applyStageMorphs();
});

els.snapCamBtn.addEventListener('click', snapCameraToCurrentView);
els.wireToggle.addEventListener('change', () => {
  state.wireframe = els.wireToggle.checked;
  applySculptMaterial();
});
els.gtToggle.addEventListener('change', () => {
  state.showGt = els.gtToggle.checked;
  if (state.gtRoot) state.gtRoot.visible = state.showGt;
});
els.lightAngle.addEventListener('input', updateKeyLight);

window.addEventListener('keydown', (e) => {
  if (e.key === 'c' || e.key === 'C') snapCameraToCurrentView();
});

function onResize() {
  const rect = els.glContainer.getBoundingClientRect();
  const w = Math.max(1, Math.floor(rect.width));
  const h = Math.max(1, Math.floor(rect.height));
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
new ResizeObserver(onResize).observe(els.glContainer);

function animate() {
  requestAnimationFrame(animate);
  controls.update();
  // Keep depth shader centered on current camera-to-target distance even during free orbit!
  if (state.sculptMode === 'depth') {
    const d = camera.position.distanceTo(controls.target);
    const span = d < 1.3 ? 0.22 : 0.55;
    depthUniforms.uNear.value = Math.max(0.05, d - span);
    depthUniforms.uFar.value = d + span;
  }
  renderer.render(scene, camera);
}
animate();

async function init() {
  try {
    const res = await fetch(`${BASE_URL}/index.json`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    state.index = await res.json();
    const subjects = state.index.subjects || [];
    els.subjectNav.innerHTML = '';
    subjects.forEach((s) => {
      const b = document.createElement('button');
      b.dataset.id = s.subject_id;
      b.textContent = s.title;
      b.addEventListener('click', () => loadSubject(s.subject_id));
      els.subjectNav.appendChild(b);
    });
    if (subjects.length > 0) {
      const paramId = new URLSearchParams(location.search).get('subject');
      const start = subjects.find((s) => s.subject_id === paramId) || subjects[0];
      await loadSubject(start.subject_id);
    } else {
      els.glStatus.textContent = 'No sculpt bundles exported yet.';
    }
  } catch (err) {
    els.glStatus.textContent = `Could not load inspector index: ${err.message}`;
  }
}

init();
