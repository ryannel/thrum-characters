/**
 * Thrum Character Creation Playground — Interactive Studio Frontend
 * Unified top-bar Model Switcher, context-aware per-stage studio rail,
 * side-by-side roll comparison, 10-point rotation rig, and live RunPod H3 control.
 */

const HAIR_COLOR_SWATCHES = [
  { label: 'Deep Mahogany', hex: '#3d1e17', value: 'deep mahogany brown with warm copper highlights' },
  { label: 'Jet Blue-Black', hex: '#141923', value: 'glossy jet blue-black' },
  { label: 'Espresso', hex: '#261a14', value: 'rich natural espresso dark brown' },
  { label: 'Warm Chestnut', hex: '#6c3e26', value: 'warm sunlit chestnut brown' },
  { label: 'Copper Auburn', hex: '#9e4122', value: 'vivid natural copper-auburn red' },
  { label: 'Honey Blonde', hex: '#c8a165', value: 'natural honey dirty blonde with darker roots' },
  { label: 'Platinum Buzz', hex: '#e2dcd2', value: 'bleached platinum blonde with natural dark roots' },
  { label: 'Silver-Grey', hex: '#adb5bd', value: 'weathered silver-grey salt-and-pepper' },
];

const state = {
  bootstrap: null,
  projects: [],
  project: null,
  stage: 'explore', // explore | confirm | wardrobe | turnaround | handoff
  framing: 'full_body', // portrait | full_body (Explore & Confirm)
  wardrobeFraming: 'full_body', // portrait | full_body (Looks)
  quality: 'draft', // draft | confirm | master
  exploreFilter: 'all',
  compareMode: false,
  compareIds: [],
  selectedGenId: null,
  inspectGenId: null,
  activeTurnView: 'front',
  turnChannel: 'photo', // photo | normal | depth | guide
  guideOpacity: 0,
  confirmZoom: 1,
  confirmPan: { x: 0, y: 0 },
  activeJobId: null,
  saveTimer: null,
  runpodOverview: null,
  runpodCatalog: null,
  runpodPollTimer: null,
};

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const err = await res.json();
      msg = err.detail || JSON.stringify(err);
    } catch (_) {}
    throw new Error(msg);
  }
  return res.json();
}

function toast(msg, kind = 'info') {
  const stack = $('#toastStack');
  const el = document.createElement('div');
  el.className = `toast ${kind}`;
  el.textContent = msg;
  stack.appendChild(el);
  setTimeout(() => el.remove(), 4200);
}

function fileUrl(charId, relpath) {
  return `/api/files/${encodeURIComponent(charId)}/${relpath.split('/').map(encodeURIComponent).join('/')}`;
}

function guideUrl(style, viewId) {
  const s = style === 'auto'
    ? (state.project?.active_provider === 'minimax_h3' ? 'mono' : 'stick')
    : style;
  return `/api/guides/${encodeURIComponent(s === 'none' ? 'mono' : s)}/${encodeURIComponent(viewId)}`;
}

function getProviderMeta(pid) {
  return (state.bootstrap?.providers || []).find((p) => p.id === pid) || null;
}

function getGen(id) {
  return (state.project?.generations || []).find((g) => g.id === id) || null;
}

// ---------- Bootstrap & Project Lifecycle ----------

async function init() {
  state.bootstrap = await api('/api/bootstrap');
  state.projects = state.bootstrap.projects || [];

  populateStaticControls();
  bindEvents();

  if (state.projects.length === 0) {
    const created = await api('/api/projects', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ title: 'Untitled Character', preset_id: 'blank_slate' }),
    });
    state.project = created;
    const nb = getProviderMeta('nano_banana');
    if (!nb?.status?.ready) {
      await patchProject({ active_provider: 'mock_studio' });
    }
    await refreshProjectsList();
  } else {
    await loadProject(state.projects[0].id);
  }

  // Silently preload live RunPod overview & GPU catalog
  refreshRunpodOverview({ quiet: true });
  loadRunpodCatalog();
}

function populateStaticControls() {
  const presetSel = $('#newCharPreset');
  presetSel.innerHTML = '';
  for (const p of Object.values(state.bootstrap.starter_presets)) {
    const opt = document.createElement('option');
    opt.value = p.id;
    opt.textContent = p.label;
    presetSel.appendChild(opt);
  }

  for (const selId of ['#poseSelect', '#turnPoseSelect']) {
    const sel = $(selId);
    sel.innerHTML = '';
    for (const pose of state.bootstrap.pose_presets) {
      const opt = document.createElement('option');
      opt.value = pose.id;
      opt.textContent = pose.short_label || pose.label;
      sel.appendChild(opt);
    }
  }

  const varSel = $('#insertVarSelect');
  varSel.innerHTML = '<option value="">+ Insert variable…</option>';
  for (const tk of state.bootstrap.prompt_tokens) {
    const opt = document.createElement('option');
    opt.value = tk.token;
    opt.textContent = `${tk.token} — ${tk.label}`;
    varSel.appendChild(opt);
  }

  const swWrap = $('#hairColorSwatches');
  swWrap.innerHTML = '';
  for (const sw of HAIR_COLOR_SWATCHES) {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'color-swatch';
    b.style.background = sw.hex;
    b.title = sw.label;
    b.addEventListener('click', () => {
      $('#lookHairColor').value = sw.value;
      toast(`Hair color set to ${sw.label}`);
    });
    swWrap.appendChild(b);
  }
}

async function refreshProjectsList() {
  const data = await api('/api/projects');
  state.projects = data.projects || [];
  const sel = $('#projectSelect');
  sel.innerHTML = '';
  for (const p of state.projects) {
    const opt = document.createElement('option');
    opt.value = p.id;
    opt.textContent = `${p.title} (${p.turnaround_count}/10)`;
    if (state.project && p.id === state.project.id) opt.selected = true;
    sel.appendChild(opt);
  }
}

async function loadProject(charId) {
  state.project = await api(`/api/projects/${encodeURIComponent(charId)}`);
  await refreshProjectsList();
  state.selectedGenId = state.project.hero_front_id
    || state.project.generations.slice().reverse().find((g) => g.stage === 'confirm')?.id
    || state.project.generations.slice().reverse().find((g) => g.starred)?.id
    || state.project.generations.slice().reverse()[0]?.id
    || null;
  renderAll();
}

async function patchProject(patch, { silent = true } = {}) {
  if (!state.project) return;
  state.project = await api(`/api/projects/${encodeURIComponent(state.project.id)}`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(patch),
  });
  if (!silent) toast('Saved', 'ok');
  renderHeaderAndRail();
}

function scheduleProjectSave(patchBuilder) {
  $('#dnaSaveState').textContent = 'Saving…';
  clearTimeout(state.saveTimer);
  state.saveTimer = setTimeout(async () => {
    try {
      await patchProject(patchBuilder());
      $('#dnaSaveState').textContent = 'Saved';
      if ($('#compiledDetails').open) refreshCompiledPrompt();
    } catch (err) {
      toast(err.message, 'err');
    }
  }, 420);
}

function insertToken(token) {
  const ta = $('#positiveInput');
  const start = ta.selectionStart ?? ta.value.length;
  const end = ta.selectionEnd ?? ta.value.length;
  ta.value = ta.value.slice(0, start) + token + ta.value.slice(end);
  ta.focus();
  ta.selectionStart = ta.selectionEnd = start + token.length;
  scheduleProjectSave(() => ({ positive_template: ta.value }));
}

// ---------- Unified Model Switcher Popover ----------

function toggleModelPopover(forceOpen = null) {
  const pop = $('#modelPopover');
  const btn = $('#modelSwitcherBtn');
  const nextOpen = forceOpen !== null ? forceOpen : pop.hidden;
  if (nextOpen) {
    renderModelPopover();
    pop.hidden = false;
    btn.setAttribute('aria-expanded', 'true');
  } else {
    pop.hidden = true;
    btn.setAttribute('aria-expanded', 'false');
  }
}

const MODEL_SHORT_DESC = {
  nano_banana: 'Google Cloud API · 1K–4K · Normal/Depth maps',
  minimax_h3: 'RunPod GPU · 7.5–22 MP · Exact seed lock',
  openai_imagegen: 'OpenAI API (gpt-image-1)',
  custom_http: 'Flux, Qwen-Image, fal, or RunPod Serverless',
  mock_studio: 'Local MakeHuman preview · zero API cost',
};

function renderModelPopover() {
  const list = $('#modelPopoverList');
  list.innerHTML = '';
  const activeId = state.project?.active_provider;
  const all = state.bootstrap?.providers || [];

  const mainModels = all.filter((p) => p.id !== 'mock_studio' && (p.status?.configured || p.id === 'minimax_h3'));
  const unconfigured = all.filter((p) => p.id !== 'mock_studio' && !p.status?.configured && p.id !== 'minimax_h3');
  const simulator = all.filter((p) => p.id === 'mock_studio');

  const appendGroup = (label, items, muted = false) => {
    if (!items.length) return;
    const hdr = document.createElement('div');
    hdr.className = 'popover-group-label';
    hdr.textContent = label;
    list.appendChild(hdr);

    for (const p of items) {
      const isSel = p.id === activeId;
      const isH3 = p.id === 'minimax_h3';
      const isReady = Boolean(p.status?.ready);

      let badgeText = 'Ready';
      let badgeCls = 'ok';
      let dotCls = 'ready';
      if (p.id === 'mock_studio') {
        badgeText = 'Offline';
        badgeCls = '';
        dotCls = 'ready';
      } else if (isH3) {
        if (isReady) {
          badgeText = 'GPU Live';
          badgeCls = 'ok';
          dotCls = 'ready';
        } else if (state.runpodOverview?.running_count > 0) {
          badgeText = 'Pod Running';
          badgeCls = 'warn';
          dotCls = 'warn';
        } else {
          badgeText = 'GPU Off';
          badgeCls = 'warn';
          dotCls = 'warn';
        }
      } else if (!isReady) {
        badgeText = p.id === 'custom_http' ? 'Set URL' : 'Add Key';
        badgeCls = '';
        dotCls = '';
      }

      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = `model-option ${isSel ? 'active' : ''} ${muted ? 'is-muted' : ''}`;
      btn.innerHTML = `
        <div class="model-option-top">
          <span class="model-option-name">
            <span class="status-dot ${dotCls}"></span>
            <span>${p.name}</span>
            ${isSel ? '<span class="model-option-check">✓</span>' : ''}
          </span>
          <span class="mini-badge ${badgeCls}">${badgeText}</span>
        </div>
        <div class="model-option-sub">${MODEL_SHORT_DESC[p.id] || p.tagline}</div>
      `;
      btn.addEventListener('click', async () => {
        await patchProject({ active_provider: p.id });
        toggleModelPopover(false);
        toast(`Selected ${p.name}`, 'ok');
        renderAll();
      });
      list.appendChild(btn);
    }
  };

  appendGroup('Image Models', mainModels, false);
  appendGroup('Needs Configuration', unconfigured, true);
  appendGroup('Dry-Run / Testing', simulator, true);
}

function formatPresetLabel(tierKey, qInfo, framing) {
  const tierName = tierKey === 'draft' ? 'Draft' : (tierKey === 'confirm' ? 'Confirm' : 'Master');
  const dims = qInfo?.[framing];
  if (Array.isArray(dims) && dims.length === 2) {
    return `${tierName} (${dims[0]}×${dims[1]})`;
  }
  if (typeof dims === 'string' && qInfo?.image_size) {
    return `${tierName} (${qInfo.image_size} · ${dims})`;
  }
  if (typeof dims === 'string') {
    return `${tierName} (${dims})`;
  }
  return qInfo?.label || tierName;
}

function setGenerationButtonsReady(prov) {
  const ready = Boolean(prov?.status?.ready);
  const reason = ready ? '' : (prov?.status?.detail || `${prov?.name || 'Model'} is not ready yet`);
  const genBtnIds = [
    '#roll4Btn', '#roll2Btn', '#roll1Btn', '#emptyRoll4Btn', '#emptyRoll1Btn',
    '#confirm2kBtn', '#confirm4kBtn',
    '#rollLookBtn', '#rollLook2Btn',
    '#runWave1Btn', '#runWave2Btn', '#runAll10Btn', '#rerollAngleBtn',
  ];
  for (const id of genBtnIds) {
    const el = $(id);
    if (!el) continue;
    el.disabled = !ready;
    if (!ready) el.title = reason;
    else el.removeAttribute('title');
  }
}

function renderContextualReadiness(prov) {
  const boxes = [$('#composerReadinessBox'), $('#wardrobeReadinessBox'), $('#turnReadinessBox')];
  if (!prov) {
    boxes.forEach((b) => { if (b) b.hidden = true; });
    return;
  }

  let html = '';
  let isLive = false;

  if (prov.id === 'minimax_h3') {
    const ov = state.runpodOverview;
    const runningPod = (ov?.pods || []).find((p) => p.status === 'RUNNING');
    const stoppedPod = (ov?.pods || []).find((p) => p.actions?.includes('start'));
    const boot = ov?.bootstrap;

    if (prov.status?.ready && runningPod) {
      isLive = true;
      html = `
        <div class="row-between">
          <strong>● ${runningPod.gpu} Live · $${runningPod.total_per_hr.toFixed(2)}/hr</strong>
          <button type="button" class="link-btn" data-open-runpod>Shut Down / Logs</button>
        </div>
      `;
    } else if (boot?.active) {
      html = `
        <div><strong>Setting up MiniMax H3…</strong> ${boot.message || ''}</div>
        <div class="readiness-inline-actions">
          <button type="button" class="btn btn-sm" data-open-runpod>Watch Progress &amp; Logs</button>
        </div>
      `;
    } else if (runningPod) {
      html = `
        <div><strong>${runningPod.gpu} is running</strong> — connect MiniMax H3 to start generating.</div>
        <div class="readiness-inline-actions">
          <button type="button" class="btn btn-sm btn-primary" data-quick-boot="${runningPod.id}">⚡ Bootstrap &amp; Connect H3</button>
          <button type="button" class="btn btn-sm" data-open-runpod>Manage Pod</button>
        </div>
      `;
    } else if (stoppedPod) {
      html = `
        <div><strong>MiniMax H3 needs a running GPU.</strong> Stopped pod ready: ${stoppedPod.gpu} ($${stoppedPod.cost_per_hr.toFixed(2)}/hr).</div>
        <div class="readiness-inline-actions">
          <button type="button" class="btn btn-sm btn-primary" data-quick-start="${stoppedPod.id}">▶ Start ${stoppedPod.gpu} (60m)</button>
          <button type="button" class="btn btn-sm" data-open-runpod>Other GPUs…</button>
        </div>
      `;
    } else {
      html = `
        <div><strong>MiniMax H3 needs a RunPod GPU</strong> (e.g. NVIDIA A40 at $0.59/hr with auto-stop protection).</div>
        <div class="readiness-inline-actions">
          <button type="button" class="btn btn-sm btn-primary" data-open-runpod>Launch GPU Pod…</button>
        </div>
      `;
    }
  } else if (!prov.status?.ready && prov.id !== 'mock_studio') {
    html = `
      <div><strong>${prov.name} isn't ready yet:</strong> ${prov.status?.detail || 'Configuration required.'}</div>
      <div class="readiness-inline-actions">
        <button type="button" class="btn btn-sm btn-accent" data-open-providers>Configure Provider…</button>
      </div>
    `;
  }

  for (const box of boxes) {
    if (!box) continue;
    if (!html) {
      box.hidden = true;
      continue;
    }
    box.hidden = false;
    box.classList.toggle('is-live', isLive);
    box.innerHTML = html;

    box.querySelector('[data-open-runpod]')?.addEventListener('click', () => openProvidersDrawer('runpod'));
    box.querySelector('[data-open-providers]')?.addEventListener('click', () => openProvidersDrawer('providers'));
    const qStart = box.querySelector('[data-quick-start]');
    if (qStart) {
      qStart.addEventListener('click', async () => {
        const pid = qStart.dataset.quickStart;
        if (!window.confirm('Start this RunPod GPU pod with a 60-minute safety auto-stop lease?')) return;
        try {
          await api(`/api/runpod/pods/${encodeURIComponent(pid)}/action`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ action: 'start', lease_minutes: 60 }),
          });
          toast('Starting RunPod GPU… opening RunPod drawer to bootstrap H3', 'ok');
          openProvidersDrawer('runpod');
        } catch (err) {
          toast(err.message, 'err');
        }
      });
    }
    const qBoot = box.querySelector('[data-quick-boot]');
    if (qBoot) {
      qBoot.addEventListener('click', async () => {
        try {
          await api(`/api/runpod/pods/${encodeURIComponent(qBoot.dataset.quickBoot)}/bootstrap`, { method: 'POST' });
          toast('Bootstrapping MiniMax H3 on pod…', 'ok');
          openProvidersDrawer('runpod');
        } catch (err) {
          toast(err.message, 'err');
        }
      });
    }
  }
}

// ---------- Rendering ----------

function renderAll() {
  updateStageLayout();
  renderHeaderAndRail();
  renderReferences();
  renderExplore();
  renderConfirm();
  renderWardrobe();
  renderTurnaround();
  renderHandoff();
  if ($('#compiledDetails').open) refreshCompiledPrompt();
  if ($('#turnCompiledDetails').open) refreshTurnCompiledPrompt();
}

function updateStageLayout() {
  const stage = state.stage;
  for (const btn of $$('#stageNav .stage-btn')) {
    btn.classList.toggle('active', btn.dataset.stage === stage);
  }

  // Context-aware left studio rail!
  const rail = $('#studioRail');
  rail.hidden = stage === 'handoff';
  $('#railModeComposer').hidden = !(stage === 'explore' || stage === 'confirm');
  $('#railModeWardrobe').hidden = stage !== 'wardrobe';
  $('#railModeTurnaround').hidden = stage !== 'turnaround';

  $('#footerExploreBtns').hidden = stage !== 'explore';
  $('#footerConfirmBtns').hidden = stage !== 'confirm';
  // Hide redundant Resolution dropdown on Stage 2 because the footer Confirm / Master buttons ARE the resolution choice
  $('#composerQualityWrap').hidden = stage === 'confirm';
  $('#framingQualityRow').classList.toggle('single-col', stage === 'confirm');

  // Main stage canvases
  $('#viewExplore').hidden = stage !== 'explore';
  $('#viewConfirm').hidden = stage !== 'confirm';
  $('#viewWardrobe').hidden = stage !== 'wardrobe';
  $('#viewTurnaround').hidden = stage !== 'turnaround';
  $('#viewHandoff').hidden = stage !== 'handoff';
}

function renderHeaderAndRail() {
  const proj = state.project;
  if (!proj) return;

  // Stepper indicators
  $('#pipHero').hidden = !proj.hero_front_id;
  $('#pipLooks').textContent = proj.looks.length ? `${proj.looks.length}` : '';
  const turnCount = Object.keys(proj.turnaround_slots || {}).length;
  $('#pipTurn').textContent = `${turnCount}/10`;
  $('#refCountBadge').textContent = String(proj.references.filter((r) => r.enabled).length);

  // Unified Top-Right Engine Pill
  const prov = getProviderMeta(proj.active_provider) || state.bootstrap.providers[0];
  if (prov) {
    const shortProv = {
      nano_banana: 'Nano Banana 3',
      minimax_h3: 'MiniMax H3',
      openai_imagegen: 'OpenAI ImageGen',
      custom_http: 'Custom HTTP',
      mock_studio: 'Studio Simulator',
    }[prov.id] || prov.name;

    $('#providerPillLabel').textContent = shortProv;
    const dot = $('#providerStatusDot');
    dot.className = `status-dot ${prov.status?.ready ? 'ready' : 'warn'}`;

    renderContextualReadiness(prov);
    setGenerationButtonsReady(prov);

    // Negative prompt badge
    $('#negModeBadge').textContent = prov.supports_negative_prompt ? 'Native' : 'Woven';
    $('#negModeBadge').className = `mini-badge ${prov.supports_negative_prompt ? 'ok' : ''}`;

    // Dynamic framing-aware Quality dropdowns (Explore uses state.framing, Turnaround is always full_body)
    const populateQualitySel = (sel, framingForLabels) => {
      const prevQ = state.quality;
      sel.innerHTML = '';
      for (const [key, qInfo] of Object.entries(prov.quality_presets || {})) {
        const opt = document.createElement('option');
        opt.value = key;
        opt.textContent = formatPresetLabel(key, qInfo, framingForLabels);
        sel.appendChild(opt);
      }
      sel.value = prevQ in (prov.quality_presets || {}) ? prevQ : 'draft';
    };
    populateQualitySel($('#qualitySelect'), state.framing);
    populateQualitySel($('#turnQualitySelect'), 'full_body');

    // Dynamic Stage 2 Confirm & Master button labels matching actual provider dimensions
    const confPreset = prov.quality_presets?.confirm;
    const mastPreset = prov.quality_presets?.master;
    $('#confirm2kBtn').textContent = `Render ${formatPresetLabel('confirm', confPreset, state.framing)}`;
    $('#confirm4kBtn').textContent = formatPresetLabel('master', mastPreset, state.framing);

    // Hide full-body Pose options when Portrait framing is selected
    $('#poseDetails').hidden = state.framing === 'portrait';

    // Stage 4 model compatibility notes for Bare Anatomy & Perception Maps
    const compatEl = $('#coverageCompatHint');
    if (compatEl) {
      const showBareWarn = proj.active_coverage === 'unobstructed_anatomy' && (prov.id === 'nano_banana' || prov.id === 'openai_imagegen');
      compatEl.hidden = !showBareWarn;
      if (showBareWarn) {
        compatEl.textContent = `${shortProv} typically refuses unobstructed anatomy. Choose Cobalt Pigment / Minimal Cover on cloud APIs, or use MiniMax H3.`;
      }
    }
    $('#runMapsBtn').textContent = prov.id === 'mock_studio'
      ? '3 · Normal & Depth Maps (Dry-Run)'
      : '3 · Normal & Depth Maps (via Nano Banana)';

    const qLabel = formatPresetLabel(state.quality, prov.quality_presets?.[state.quality], state.framing);
    const seedLabel = proj.seed_locked ? `🔒 ${proj.seed}` : '🎲 Rand';
    $('#footerEngineSummary').textContent = state.stage === 'confirm'
      ? `${shortProv} · ${state.framing === 'portrait' ? 'Portrait' : 'Full Body'} · ${seedLabel}`
      : `${shortProv} · ${qLabel} · ${seedLabel}`;
    $('#wardrobeEngineSummary').textContent = `${shortProv} · ${seedLabel}`;
    $('#turnEngineSummary').textContent = `${shortProv} · ${seedLabel}`;
  }

  // Count non-empty optional persistent Character Variables (invisible on a clean blank slate!)
  const dna = proj.dna || {};
  const varKeys = ['age', 'gender_presentation', 'ancestry_complexion', 'build', 'face_structure', 'eyes', 'nose_lips', 'distinctive_marks'];
  const filledVars = varKeys.filter((k) => String(dna[k] || '').trim().length > 0);
  $('#varsCountBadge').textContent = String(filledVars.length);
  const varsStrip = $('#activeVarsStrip');
  if (filledVars.length > 0) {
    varsStrip.hidden = false;
    $('#activeVarsLabel').textContent = `+ ${filledVars.length} persistent character variable${filledVars.length === 1 ? '' : 's'} attached`;
  } else {
    varsStrip.hidden = true;
  }

  // Stage-specific Identity/Source Anchor Cards
  const heroGen = getGen(proj.hero_front_id);
  const selGen = getGen(state.selectedGenId);
  const confirmCard = $('#confirmAnchorCard');
  if (confirmCard) {
    confirmCard.hidden = state.stage !== 'confirm';
    if (selGen) {
      $('#confirmAnchorImg').src = fileUrl(proj.id, selGen.image_relpath);
      $('#confirmAnchorImg').hidden = false;
      $('#confirmAnchorTitle').textContent = `Seed ${selGen.seed} · ${selGen.width}×${selGen.height}`;
      $('#confirmAnchorSub').textContent = `${selGen.stage} take · locked seed for High-Res`;
    } else {
      $('#confirmAnchorImg').hidden = true;
      $('#confirmAnchorTitle').textContent = 'Fresh High-Res Take';
      $('#confirmAnchorSub').textContent = 'Or select a roll from Concept first';
    }
  }

  const updateIdentityAnchor = (cardEl, imgEl, titleEl, subEl) => {
    if (!cardEl) return;
    if (heroGen) {
      cardEl.classList.add('is-locked');
      imgEl.src = fileUrl(proj.id, heroGen.image_relpath);
      imgEl.hidden = false;
      titleEl.textContent = `Locked Hero · Seed ${heroGen.seed}`;
      subEl.textContent = 'Face & build anchored automatically';
    } else {
      cardEl.classList.remove('is-locked');
      imgEl.hidden = true;
      titleEl.textContent = proj.positive_template?.trim() ? 'Using Concept prompt' : 'No Hero locked yet';
      subEl.textContent = 'Lock a Hero in Step 2 for tighter face consistency';
    }
  };
  updateIdentityAnchor($('#wardrobeAnchorCard'), $('#wardrobeAnchorImg'), $('#wardrobeAnchorTitle'), $('#heroAnchorStatus'));
  updateIdentityAnchor($('#turnAnchorCard'), $('#turnAnchorImg'), $('#turnAnchorTitle'), $('#turnAnchorSub'));

  // Seed controls
  $('#seedInput').value = proj.seed;
  const lockBtn = $('#seedLockBtn');
  lockBtn.textContent = proj.seed_locked ? '🔒' : '🎲';
  lockBtn.classList.toggle('locked', proj.seed_locked);
  $('#seedStateHint').textContent = proj.seed_locked ? 'Locked (repeatable)' : 'Random each roll';

  // Pose & guide controls
  $('#poseSelect').value = proj.active_pose;
  $('#turnPoseSelect').value = proj.active_pose;
  const poseMeta = (state.bootstrap.pose_presets || []).find((p) => p.id === proj.active_pose);
  $('#poseSummaryChip').textContent = poseMeta?.short_label || proj.active_pose;
  $('#guideStyleSelect').value = proj.guide_style || 'auto';
  $('#turnGuideStyleSelect').value = proj.guide_style || 'auto';

  // Prompts
  if (document.activeElement !== $('#positiveInput')) {
    $('#positiveInput').value = proj.positive_template || '';
  }
  if (document.activeElement !== $('#negativeInput')) {
    $('#negativeInput').value = proj.negative_prompt || '';
  }

  // Character DNA fields
  for (const el of $$('[data-dna]')) {
    const key = el.dataset.dna;
    if (document.activeElement !== el) {
      el.value = proj.dna[key] ?? '';
    }
  }

  // Coverage cards in Stage 4
  for (const btn of $$('#coverageCards .cov-card')) {
    btn.classList.toggle('active', btn.dataset.cov === proj.active_coverage);
  }
}

function renderReferences() {
  const proj = state.project;
  if (!proj) return;

  // 1. Inline compact strip inside Compose tab
  const inlineStrip = $('#inlineRefStrip');
  const activeRefs = proj.references.filter((r) => r.enabled);
  if (!activeRefs.length) {
    inlineStrip.innerHTML = '<div class="inline-ref-empty" id="inlineAddRefBtn">No reference images attached · Click to upload face, outfit or hair ref</div>';
    $('#inlineAddRefBtn').addEventListener('click', () => switchRailTab('refs'));
  } else {
    inlineStrip.innerHTML = activeRefs.map((ref) => `
      <div class="inline-ref-thumb" title="${ref.label} (${ref.role})">
        <img src="${fileUrl(proj.id, 'refs/' + ref.filename)}" alt="${ref.label}">
        <span>${ref.role}</span>
      </div>
    `).join('');
  }

  // 2. Full Reference Library tab
  const list = $('#refList');
  if (!proj.references.length) {
    list.innerHTML = '<div class="muted-xs" style="padding:12px;text-align:center;">No reference images yet. Upload a portrait, outfit board, or hair inspiration above.</div>';
    return;
  }
  list.innerHTML = '';
  for (const ref of proj.references) {
    const card = document.createElement('div');
    card.className = `ref-card ${ref.enabled ? '' : 'disabled'}`;
    card.innerHTML = `
      <img src="${fileUrl(proj.id, 'refs/' + ref.filename)}" alt="${ref.label}">
      <div class="ref-card-meta">
        <strong title="${ref.label}">${ref.label}</strong>
        <select class="select-clean compact-select" data-ref-role="${ref.id}">
          ${state.bootstrap.reference_roles.map((r) => `<option value="${r}" ${r === ref.role ? 'selected' : ''}>${r}</option>`).join('')}
        </select>
        <span class="muted-xs">${ref.width}×${ref.height}</span>
      </div>
      <div style="display:flex;flex-direction:column;gap:5px;align-items:flex-end;">
        <input type="checkbox" ${ref.enabled ? 'checked' : ''} data-ref-toggle="${ref.id}" title="Include in prompt">
        <button class="tiny-btn" data-ref-del="${ref.id}" title="Remove reference">✕</button>
      </div>
    `;
    list.appendChild(card);
  }

  for (const sel of $$('[data-ref-role]')) {
    sel.addEventListener('change', async () => {
      await api(`/api/projects/${proj.id}/references/${sel.dataset.refRole}`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ role: sel.value }),
      });
      await loadProject(proj.id);
    });
  }
  for (const chk of $$('[data-ref-toggle]')) {
    chk.addEventListener('change', async () => {
      await api(`/api/projects/${proj.id}/references/${chk.dataset.refToggle}`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ enabled: chk.checked }),
      });
      await loadProject(proj.id);
    });
  }
  for (const btn of $$('[data-ref-del]')) {
    btn.addEventListener('click', async () => {
      await api(`/api/projects/${proj.id}/references/${btn.dataset.refDel}`, { method: 'DELETE' });
      await loadProject(proj.id);
      toast('Reference removed');
    });
  }
}

function renderExplore() {
  const proj = state.project;
  if (!proj) return;
  let items = proj.generations.filter((g) => g.stage !== 'turnaround').slice().reverse();
  if (state.exploreFilter === 'starred') items = items.filter((g) => g.starred);
  else if (state.exploreFilter === 'portrait') items = items.filter((g) => g.framing === 'portrait');
  else if (state.exploreFilter === 'full_body') items = items.filter((g) => g.framing === 'full_body');

  $('#exploreCountLabel').textContent = `${items.length} roll${items.length === 1 ? '' : 's'}`;
  $('#exploreEmpty').hidden = items.length > 0;
  $('#compareSelectBar').hidden = !state.compareMode;
  $('#compareModeBtn').classList.toggle('btn-accent', state.compareMode);
  $('#openCompareNowBtn').disabled = state.compareIds.length !== 2;
  $('#compareSelectHint').textContent = state.compareIds.length === 2
    ? '2 rolls selected — ready to compare side-by-side.'
    : `Select 2 rolls below to compare (${state.compareIds.length}/2 selected).`;

  const grid = $('#exploreGrid');
  grid.hidden = items.length === 0;
  grid.innerHTML = '';

  for (const g of items) {
    const isHero = proj.hero_front_id === g.id;
    const isPicked = state.compareIds.includes(g.id);
    const card = document.createElement('div');
    card.className = `roll-card ${g.framing === 'portrait' ? 'is-portrait' : ''} ${isHero ? 'is-hero' : ''} ${isPicked ? 'compare-picked' : ''}`;
    const provShort = g.provider === 'mock_studio' ? 'DRY-RUN' : (g.provider === 'minimax_h3' ? 'H3' : g.provider.replace('_', ' '));
    card.innerHTML = `
      <div class="roll-thumb-wrap" data-inspect="${g.id}">
        <img src="${fileUrl(proj.id, g.image_relpath)}" alt="${g.stage} roll" loading="lazy">
        <div class="roll-hover-bar">
          ${isHero ? '<span class="hero-tag">★ HERO</span>' : '<span></span>'}
          <button class="btn btn-sm btn-primary" data-to-confirm="${g.id}" title="Inspect & upscale at high resolution">High-Res ↗</button>
        </div>
      </div>
      <div class="roll-foot">
        <div class="roll-foot-top">
          <span class="muted-xs mono">${provShort.toUpperCase()} · ${g.width}×${g.height}</span>
          <button class="tiny-btn ${g.starred ? 'starred' : ''}" data-star="${g.id}" title="Star favorite">★</button>
        </div>
        <div class="roll-foot-bot">
          <button class="tiny-btn mono" data-use-seed="${g.seed}" title="Lock this seed">🔒 ${g.seed}</button>
          <span class="muted-xs">${g.quality_tier}</span>
        </div>
      </div>
    `;
    grid.appendChild(card);
  }

  for (const el of $$('#exploreGrid [data-inspect]')) {
    el.addEventListener('click', (ev) => {
      if (ev.target.closest('button')) return;
      const gid = el.dataset.inspect;
      if (state.compareMode) {
        if (state.compareIds.includes(gid)) {
          state.compareIds = state.compareIds.filter((x) => x !== gid);
        } else if (state.compareIds.length < 2) {
          state.compareIds.push(gid);
        } else {
          state.compareIds = [state.compareIds[1], gid];
        }
        renderExplore();
      } else {
        openInspectModal(gid);
      }
    });
  }
  for (const btn of $$('#exploreGrid [data-use-seed]')) {
    btn.addEventListener('click', async () => {
      const s = Number(btn.dataset.useSeed);
      await patchProject({ seed: s, seed_locked: true });
      toast(`Locked seed ${s}`, 'ok');
    });
  }
  for (const btn of $$('#exploreGrid [data-star]')) {
    btn.addEventListener('click', async () => {
      const g = getGen(btn.dataset.star);
      await patchGeneration(g.id, { starred: !g.starred });
    });
  }
  for (const btn of $$('#exploreGrid [data-to-confirm]')) {
    btn.addEventListener('click', async (ev) => {
      ev.stopPropagation();
      const g = getGen(btn.dataset.toConfirm);
      state.selectedGenId = g.id;
      await patchProject({ seed: g.seed, seed_locked: true });
      switchStage('confirm');
    });
  }
}

function openCompareModal() {
  const [a, b] = state.compareIds.map(getGen);
  if (!a || !b) return;
  const body = $('#compareModalBody');
  body.innerHTML = [a, b].map((g, i) => `
    <div class="compare-col">
      <img src="${fileUrl(state.project.id, g.image_relpath)}" alt="Candidate ${i + 1}">
      <div class="compare-col-foot">
        <div>
          <strong>Option ${i === 0 ? 'A' : 'B'}</strong>
          <div class="muted-xs mono">Seed ${g.seed} · ${g.width}×${g.height} · ${g.provider}</div>
        </div>
        <button class="btn btn-sm btn-primary" data-pick-winner="${g.id}">Pick &amp; Confirm 2K↗</button>
      </div>
    </div>
  `).join('');

  for (const btn of $$('[data-pick-winner]')) {
    btn.addEventListener('click', async () => {
      const g = getGen(btn.dataset.pickWinner);
      state.selectedGenId = g.id;
      state.compareMode = false;
      state.compareIds = [];
      $('#compareModal').hidden = true;
      await patchProject({ seed: g.seed, seed_locked: true });
      switchStage('confirm');
      toast(`Locked seed ${g.seed} — ready for 2K/4K confirm`, 'ok');
    });
  }
  $('#compareModal').hidden = false;
}

function renderConfirm() {
  const proj = state.project;
  if (!proj) return;
  const g = getGen(state.selectedGenId) || getGen(proj.hero_front_id) || proj.generations.slice().reverse()[0] || null;
  state.selectedGenId = g?.id || null;

  const img = $('#confirmImg');
  const empty = $('#confirmEmpty');
  const hud = $('#confirmMetaOverlay');

  if (!g) {
    img.hidden = true;
    hud.hidden = true;
    empty.hidden = false;
    $('#confirmInfoCard').textContent = 'No take selected yet. Roll a draft in Explore or click Render 2K Confirm.';
  } else {
    img.hidden = false;
    hud.hidden = false;
    empty.hidden = true;
    img.src = fileUrl(proj.id, g.image_relpath);
    applyConfirmTransform();
    const isHero = proj.hero_front_id === g.id;
    hud.textContent = `${g.width}×${g.height} · ${g.provider} · Seed ${g.seed} · ${Math.round(state.confirmZoom * 100)}%`;
    $('#lockHeroFrontBtn').textContent = isHero ? '✓ Locked as Hero Front' : '★ Lock as Hero Front';
    $('#confirmInfoCard').innerHTML = `
      <div><strong>${g.stage.toUpperCase()}</strong> · ${g.framing.replace('_', ' ')}</div>
      <div class="mono" style="margin-top:4px;">Seed: ${g.seed} · ${g.width}×${g.height}</div>
      <div>Model: ${g.model}</div>
      <div>Time: ${g.duration_s}s · Pose: ${g.pose_preset}</div>
    `;
  }

  const strip = $('#confirmStrip');
  strip.innerHTML = '';
  const candidates = proj.generations
    .filter((x) => x.stage !== 'turnaround')
    .slice()
    .reverse()
    .slice(0, 12);
  for (const item of candidates) {
    const div = document.createElement('div');
    div.className = `mini-thumb ${item.id === state.selectedGenId ? 'active' : ''}`;
    div.innerHTML = `<img src="${fileUrl(proj.id, item.image_relpath)}" alt="">`;
    div.addEventListener('click', () => {
      state.selectedGenId = item.id;
      resetConfirmZoom();
      renderConfirm();
    });
    strip.appendChild(div);
  }
}

function applyConfirmTransform() {
  const img = $('#confirmImg');
  img.style.transform = `translate(${state.confirmPan.x}px, ${state.confirmPan.y}px) scale(${state.confirmZoom})`;
  $('#confirmResetZoom').textContent = `${state.confirmZoom.toFixed(1)}×`;
}

function resetConfirmZoom() {
  state.confirmZoom = 1;
  state.confirmPan = { x: 0, y: 0 };
  applyConfirmTransform();
}

function setConfirmCrop(crop) {
  for (const b of $$('#confirmCropBtns button')) b.classList.toggle('active', b.dataset.crop === crop);
  if (crop === 'full') resetConfirmZoom();
  else if (crop === 'face') { state.confirmZoom = 2.8; state.confirmPan = { x: 0, y: 240 }; }
  else if (crop === 'eyes') { state.confirmZoom = 4.6; state.confirmPan = { x: 0, y: 420 }; }
  else if (crop === 'hands') { state.confirmZoom = 2.4; state.confirmPan = { x: 0, y: 40 }; }
  else if (crop === 'feet') { state.confirmZoom = 2.8; state.confirmPan = { x: 0, y: -320 }; }
  applyConfirmTransform();
}

function renderWardrobe() {
  const proj = state.project;
  if (!proj) return;

  const list = $('#looksList');
  list.innerHTML = '';
  if (!proj.looks.length) {
    list.innerHTML = '<div class="muted-xs" style="padding:4px 2px;">No saved looks yet. Describe a hairstyle &amp; outfit below to create your first Look.</div>';
  }
  for (const lk of proj.looks) {
    const active = lk.id === proj.active_look_id;
    const item = document.createElement('div');
    item.className = `look-item ${active ? 'active' : ''}`;
    item.innerHTML = `
      <div class="look-item-info">
        <strong>${lk.name}</strong>
        <span>${lk.hair_color || ''} · ${lk.outfit || ''}</span>
      </div>
      <button class="tiny-btn" data-del-look="${lk.id}" title="Delete look">✕</button>
    `;
    item.addEventListener('click', async (ev) => {
      if (ev.target.closest('[data-del-look]')) return;
      await patchProject({ active_look_id: lk.id });
      renderWardrobe();
    });
    list.appendChild(item);
  }

  for (const b of $$('[data-del-look]')) {
    b.addEventListener('click', async (ev) => {
      ev.stopPropagation();
      await api(`/api/projects/${proj.id}/looks/${b.dataset.delLook}`, { method: 'DELETE' });
      await loadProject(proj.id);
      toast('Look deleted');
    });
  }

  const activeLook = proj.looks.find((l) => l.id === proj.active_look_id) || proj.looks[0] || null;
  $('#wardrobeActiveLookTitle').textContent = activeLook ? `Lookbook · ${activeLook.name}` : 'Lookbook Renders';
  $('#lookEditorHeading').textContent = activeLook ? 'EDIT ACTIVE LOOK' : 'CREATE FIRST LOOK';
  if (activeLook) {
    $('#lookNameInput').value = activeLook.name || '';
    $('#lookHairStyle').value = activeLook.hair_style || '';
    $('#lookHairColor').value = activeLook.hair_color || '';
    $('#lookFacialHair').value = activeLook.facial_hair || 'none';
    $('#lookOutfit').value = activeLook.outfit || '';
    $('#lookFootwear').value = activeLook.footwear || '';
    $('#lookAccessories').value = activeLook.accessories || 'none';
  } else {
    $('#lookNameInput').value = '';
    $('#lookHairStyle').value = '';
    $('#lookHairColor').value = '';
    $('#lookFacialHair').value = '';
    $('#lookOutfit').value = '';
    $('#lookFootwear').value = '';
    $('#lookAccessories').value = '';
  }

  const grid = $('#wardrobeGrid');
  const wItems = proj.generations.filter((g) => g.stage === 'wardrobe').slice().reverse();
  grid.innerHTML = '';
  if (!wItems.length) {
    grid.innerHTML = '<div class="empty-inline" style="grid-column:1/-1;">Click <strong>Render Active Look</strong> in the left studio rail to test hairstyles, colors, and outfits on your locked character.</div>';
    return;
  }
  for (const g of wItems) {
    const lkName = proj.looks.find((l) => l.id === g.look_id)?.name || 'Look';
    const card = document.createElement('div');
    card.className = 'roll-card';
    card.innerHTML = `
      <div class="roll-thumb-wrap" data-inspect="${g.id}">
        <img src="${fileUrl(proj.id, g.image_relpath)}" alt="${lkName}" loading="lazy">
      </div>
      <div class="roll-foot">
        <div class="roll-foot-top">
          <strong class="roll-foot-title" title="${lkName}">${lkName}</strong>
          <span class="muted-xs mono">${g.width}×${g.height}</span>
        </div>
        <div class="roll-foot-bot">
          <span class="muted-xs mono">Seed ${g.seed}</span>
          <button class="tiny-btn ${g.starred ? 'starred' : ''}" data-star="${g.id}">★</button>
        </div>
      </div>
    `;
    grid.appendChild(card);
  }
  for (const el of $$('#wardrobeGrid [data-inspect]')) {
    el.addEventListener('click', () => openInspectModal(el.dataset.inspect));
  }
  for (const btn of $$('#wardrobeGrid [data-star]')) {
    btn.addEventListener('click', async () => {
      const g = getGen(btn.dataset.star);
      await patchGeneration(g.id, { starred: !g.starred });
    });
  }
}

function renderTurnaround() {
  const proj = state.project;
  if (!proj || !state.bootstrap) return;
  const views = state.bootstrap.views_10;
  const slots = proj.turnaround_slots || {};
  const maps = proj.turnaround_maps || {};
  const completedCount = Object.keys(slots).length;
  $('#turnProgressText').textContent = `${completedCount} / ${views.length} views ready`;

  // Compact Turntable Orbit Bar (no redundant 10-pill cloud duplicating the 2x5 contact sheet)
  const ring = state.bootstrap.orbit_ring || [];
  const curSpec = views.find((v) => v.id === state.activeTurnView) || views[0];
  const ringIdx = ring.indexOf(curSpec.id);
  $('#orbitPosLabel').textContent = ringIdx >= 0
    ? `${curSpec.short_label} · ${ringIdx + 1}/${ring.length}`
    : `${curSpec.short_label} · Pitch`;
  $('#orbitAboveBtn').classList.toggle('btn-accent', curSpec.id === 'above');
  $('#orbitBelowBtn').classList.toggle('btn-accent', curSpec.id === 'below');

  $('#turnActiveTitle').textContent = `${curSpec.label} · Wave ${curSpec.wave}`;
  const gid = slots[curSpec.id];
  const rec = gid ? getGen(gid) : null;
  const vmaps = maps[curSpec.id] || {};

  const mainImg = $('#turnMainImg');
  const guideOv = $('#turnGuideOverlay');
  const emptyMsg = $('#turnEmptyMsg');
  const hud = $('#turnHud');

  let mainSrc = null;
  if (state.turnChannel === 'guide') mainSrc = guideUrl(proj.guide_style, curSpec.id);
  else if (state.turnChannel === 'normal' && vmaps.normal) mainSrc = fileUrl(proj.id, vmaps.normal);
  else if (state.turnChannel === 'depth' && vmaps.depth) mainSrc = fileUrl(proj.id, vmaps.depth);
  else if (state.turnChannel === 'photo' && rec) mainSrc = fileUrl(proj.id, rec.image_relpath);

  if (mainSrc) {
    mainImg.src = mainSrc;
    mainImg.hidden = false;
    emptyMsg.hidden = true;
  } else {
    mainImg.hidden = true;
    emptyMsg.hidden = false;
  }

  if (state.guideOpacity > 0 && state.turnChannel !== 'guide') {
    guideOv.src = guideUrl(proj.guide_style, curSpec.id);
    guideOv.style.opacity = String(state.guideOpacity / 100);
    guideOv.hidden = false;
  } else {
    guideOv.hidden = true;
  }

  const qcText = rec?.qc ? ` · IoU ${rec.qc.aligned_iou} ${rec.qc.passed ? '✓' : '⚠'}` : '';
  hud.textContent = rec
    ? `${curSpec.short_label} · ${rec.width}×${rec.height} · Seed ${rec.seed}${qcText}`
    : `${curSpec.short_label} · Pending`;

  const grid = $('#turnGrid');
  grid.innerHTML = '';
  for (const v of views) {
    const vgid = slots[v.id];
    const vrec = vgid ? getGen(vgid) : null;
    const tile = document.createElement('div');
    tile.className = `turn-tile ${v.id === state.activeTurnView ? 'active' : ''}`;
    let qcBadge = `<span class="qc-dot wait">W${v.wave}</span>`;
    if (vrec?.qc) {
      const iouNum = Number(vrec.qc.aligned_iou);
      const iouShort = iouNum >= 0.995 ? '1.0' : iouNum.toFixed(2).replace(/^0/, '');
      qcBadge = `<span class="qc-dot ${vrec.qc.passed ? 'pass' : 'warn'}" title="Silhouette IoU ${iouNum.toFixed(2)}">${vrec.qc.passed ? '✓' : '⚠'}${iouShort}</span>`;
    } else if (vrec) {
      qcBadge = '<span class="qc-dot pass">✓</span>';
    }
    tile.innerHTML = `
      <div class="turn-tile-img">
        ${vrec
          ? `<img src="${fileUrl(proj.id, vrec.image_relpath)}" alt="${v.label}" loading="lazy">`
          : `<img class="ghost-guide" src="${guideUrl('mono', v.id)}" alt="${v.label} guide" loading="lazy">`
        }
      </div>
      <div class="turn-tile-foot">
        <strong>${v.short_label}</strong>
        ${qcBadge}
      </div>
    `;
    tile.addEventListener('click', () => {
      state.activeTurnView = v.id;
      renderTurnaround();
      if ($('#turnCompiledDetails').open) refreshTurnCompiledPrompt();
    });
    grid.appendChild(tile);
  }
}

function renderHandoff() {
  const proj = state.project;
  if (!proj || !state.bootstrap) return;
  const slots = proj.turnaround_slots || {};
  const maps = proj.turnaround_maps || {};
  const viewsDone = Object.keys(slots).length;
  const mapsDone = Object.keys(maps).length;

  $('#handoffViewCount').textContent = `${viewsDone}/10 views`;

  const checks = [
    { label: 'Locked Hero Front', ok: Boolean(proj.hero_front_id), detail: proj.hero_front_id ? 'Locked' : 'Lock in High-Res →', jump: 'confirm' },
    { label: 'Wardrobe & Hair Looks', ok: proj.looks.length > 0, detail: `${proj.looks.length} look(s)`, jump: 'wardrobe' },
    { label: '10-Point Turnaround Sheet', ok: viewsDone === 10, detail: viewsDone === 10 ? '10/10 ready' : `${viewsDone}/10 · Finish →`, jump: 'turnaround' },
    { label: 'Normal & Depth Maps', ok: mapsDone >= 4, detail: mapsDone >= 4 ? `${mapsDone}/10 mapped` : `${mapsDone}/10 · Predict →`, jump: 'turnaround' },
  ];

  $('#handoffChecklist').innerHTML = checks.map((c) => `
    <div class="check-item ${c.ok ? 'done' : ''}">
      <span>${c.ok ? '✓' : '○'} ${c.label}</span>
      ${c.ok
        ? `<span class="mini-badge ok">${c.detail}</span>`
        : `<button type="button" class="btn btn-sm" data-handoff-jump="${c.jump}">${c.detail}</button>`
      }
    </div>
  `).join('');
  for (const b of $$('[data-handoff-jump]')) {
    b.addEventListener('click', () => switchStage(b.dataset.handoffJump));
  }

  const strip = $('#handoffStrip');
  strip.innerHTML = '';
  for (const v of state.bootstrap.views_10) {
    const gid = slots[v.id];
    const rec = gid ? getGen(gid) : null;
    const slot = document.createElement('div');
    slot.className = 'handoff-strip-slot';
    slot.innerHTML = `
      ${rec ? `<img src="${fileUrl(proj.id, rec.image_relpath)}" alt="${v.label}">` : `<img style="opacity:0.2" src="${guideUrl('mono', v.id)}" alt="">`}
      <span>${v.short_label}</span>
    `;
    strip.appendChild(slot);
  }
}

// ---------- Navigation Helpers ----------

function switchStage(stage) {
  state.stage = stage;
  updateStageLayout();
  renderHeaderAndRail();
  if (stage === 'confirm') renderConfirm();
  if (stage === 'wardrobe') renderWardrobe();
  if (stage === 'turnaround') renderTurnaround();
  if (stage === 'handoff') renderHandoff();
  if ($('#compiledDetails').open) refreshCompiledPrompt();
}

function switchRailTab(target) {
  for (const t of $$('.rail-tab')) t.classList.toggle('active', t.dataset.rail === target);
  $('#railCompose').hidden = target !== 'compose';
  $('#railDna').hidden = target !== 'dna';
  $('#railRefs').hidden = target !== 'refs';
}

// ---------- Generation & Job Polling ----------

async function runGeneration(payload) {
  const proj = state.project;
  if (!proj) return;
  try {
    const res = await api(`/api/projects/${encodeURIComponent(proj.id)}/generate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    watchJob(res.job);
  } catch (err) {
    toast(err.message, 'err');
  }
}

function watchJob(initialJob) {
  state.activeJobId = initialJob.id;
  updateJobBanner(initialJob);

  const timer = setInterval(async () => {
    try {
      const { job } = await api(`/api/jobs/${encodeURIComponent(initialJob.id)}`);
      updateJobBanner(job);
      if (job.status === 'done' || job.status === 'error') {
        clearInterval(timer);
        state.activeJobId = null;
        setTimeout(() => { $('#jobBanner').hidden = true; }, 1400);
        await loadProject(state.project.id);
        if (job.generated_ids?.length) {
          state.selectedGenId = job.generated_ids[job.generated_ids.length - 1];
          renderAll();
          toast(`Generated ${job.generated_ids.length} image(s)`, 'ok');
        }
        if (job.errors?.length) {
          toast(`Error: ${job.errors[0]}`, 'err');
        }
      }
    } catch (err) {
      clearInterval(timer);
      $('#jobBanner').hidden = true;
      toast(err.message, 'err');
    }
  }, 650);
}

function updateJobBanner(job) {
  const banner = $('#jobBanner');
  banner.hidden = false;
  const pct = job.total ? Math.max(8, Math.round((job.completed / job.total) * 100)) : 20;
  $('#jobBannerTitle').textContent = `${job.stage.toUpperCase()} · ${job.provider}`;
  $('#jobBannerDetail').textContent = job.current_view
    ? `Working on ${job.current_view} (${job.completed}/${job.total})`
    : `Completed ${job.completed}/${job.total}`;
  $('#jobProgressFill').style.width = `${pct}%`;
}

async function patchGeneration(genId, patch) {
  state.project = await api(`/api/projects/${encodeURIComponent(state.project.id)}/generations/${encodeURIComponent(genId)}`, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(patch),
  });
  renderAll();
}

async function refreshCompiledPrompt() {
  if (!state.project) return;
  try {
    const res = await api(`/api/projects/${encodeURIComponent(state.project.id)}/compile-prompt`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        stage: state.stage === 'confirm' ? 'confirm' : 'explore',
        framing: state.framing,
        view_id: 'front',
        provider_id: state.project.active_provider,
        look_id: state.project.active_look_id,
        pose_preset: state.project.active_pose,
        coverage_mode: 'clothed_turnaround',
        custom_positive: $('#positiveInput').value,
        custom_negative: $('#negativeInput').value,
        use_pose_guide: $('#usePoseGuideToggle').checked,
      }),
    });
    $('#compiledText').textContent = res.positive + (res.negative ? `\n\n[NEGATIVE]\n${res.negative}` : '');
    $('#compiledWarnings').textContent = (res.warnings || []).join(' ');
    $('#compiledBindings').innerHTML = (res.reference_bindings || []).map(
      (b, idx) => `<span class="mini-badge accent">#${idx + 1} ${b.role}: ${b.label}</span>`
    ).join('');
  } catch (err) {
    $('#compiledText').textContent = `Preview error: ${err.message}`;
  }
}

async function refreshTurnCompiledPrompt() {
  if (!state.project) return;
  try {
    const res = await api(`/api/projects/${encodeURIComponent(state.project.id)}/compile-prompt`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        stage: 'turnaround',
        framing: 'full_body',
        view_id: state.activeTurnView,
        provider_id: state.project.active_provider,
        look_id: state.project.active_look_id,
        pose_preset: state.project.active_pose,
        coverage_mode: state.project.active_coverage,
        use_pose_guide: true,
      }),
    });
    $('#turnCompiledText').textContent = res.positive + (res.negative ? `\n\n[NEGATIVE]\n${res.negative}` : '');
    $('#turnCompiledBindings').innerHTML = (res.reference_bindings || []).map(
      (b, idx) => `<span class="mini-badge accent">#${idx + 1} ${b.role}: ${b.label}</span>`
    ).join('');
  } catch (err) {
    $('#turnCompiledText').textContent = `Preview error: ${err.message}`;
  }
}

// ---------- Modals & RunPod Control Center ----------

function openInspectModal(genId) {
  const g = getGen(genId);
  if (!g) return;
  state.inspectGenId = genId;
  $('#inspectTitle').textContent = `${g.stage.toUpperCase()} · ${g.view}`;
  $('#inspectMeta').textContent = `${g.width}×${g.height} · ${g.provider} · Seed ${g.seed} · ${g.duration_s}s`;
  $('#inspectImg').src = fileUrl(state.project.id, g.image_relpath);
  $('#inspectPromptPre').textContent = g.compiled_prompt + (g.negative_prompt ? `\n\n[NEGATIVE]\n${g.negative_prompt}` : '');
  $('#inspectExtraMeta').innerHTML = `
    <div><strong>Model:</strong> ${g.model}</div>
    <div><strong>Quality:</strong> ${g.quality_tier} · <strong>Coverage:</strong> ${g.coverage_mode}</div>
    <div><strong>Guide:</strong> ${g.guide_used || 'None'} · <strong>SHA:</strong> <code>${g.sha256.slice(0, 14)}…</code></div>
  `;
  $('#inspectStarBtn').textContent = g.starred ? '★ Starred' : '☆ Star';
  $('#inspectModal').hidden = false;
}

async function openProvidersDrawer(defaultTab = 'runpod') {
  toggleModelPopover(false);
  switchDrawerTab(defaultTab);
  $('#providersModal').hidden = false;
  await Promise.all([renderProvidersTab(), refreshRunpodOverview(), loadRunpodCatalog()]);
}

function switchDrawerTab(tab) {
  for (const b of $$('.drawer-tab')) b.classList.toggle('active', b.dataset.drawerTab === tab);
  $('#drawerTabRunpod').hidden = tab !== 'runpod';
  $('#drawerTabProviders').hidden = tab !== 'providers';
}

async function renderProvidersTab() {
  const data = await api('/api/providers');
  state.bootstrap.providers = data.providers;
  renderHeaderAndRail();
  const list = $('#providersList');
  list.innerHTML = '';

  for (const p of data.providers) {
    const isSel = state.project?.active_provider === p.id;
    const card = document.createElement('div');
    card.className = `provider-card ${isSel ? 'selected' : ''}`;
    const schemaFields = (p.extra_settings_schema || []).map((f) => {
      const cur = p.config?.[f.key] ?? f.default ?? '';
      if (f.type === 'select') {
        return `<label class="field-stack"><span>${f.label}</span><select class="select-clean" data-pconf="${p.id}:${f.key}">${f.options.map((o) => `<option value="${o}" ${o === cur ? 'selected' : ''}>${o}</option>`).join('')}</select></label>`;
      }
      return `<label class="field-stack"><span>${f.label}</span><input class="text-clean" type="${f.type === 'number' ? 'number' : 'text'}" step="${f.step || '1'}" value="${cur}" data-pconf="${p.id}:${f.key}"></label>`;
    }).join('');

    card.innerHTML = `
      <div class="row-between">
        <div>
          <strong>${p.name}</strong>
          <span class="muted-xs"> · ${p.vendor}</span>
        </div>
        <div style="display:flex;gap:6px;align-items:center;">
          <span class="mini-badge ${p.status?.ready ? 'ok' : 'warn'}">${p.status?.ready ? 'Ready' : 'Setup Needed'}</span>
          <button class="btn btn-sm ${isSel ? 'btn-primary' : 'btn-accent'}" data-select-prov="${p.id}">${isSel ? 'Active' : 'Use'}</button>
        </div>
      </div>
      <div class="muted-xs">${p.tagline}</div>
      <div class="muted-xs" style="color:${p.status?.ready ? '#7ee787' : 'var(--warn)'}">${p.status?.detail || ''}</div>
      ${schemaFields ? `<div class="provider-settings-grid">${schemaFields}</div>` : ''}
      ${schemaFields ? `<div style="display:flex;gap:6px;justify-content:flex-end;">
        ${p.id === 'minimax_h3' ? '<button class="btn btn-sm" data-goto-runpod-tab>Manage RunPod Pods →</button><button class="btn btn-sm" data-test-h3>Test Manual URL</button>' : ''}
        <button class="btn btn-sm btn-accent" data-save-prov="${p.id}">Save Settings</button>
      </div>` : ''}
    `;
    list.appendChild(card);
  }

  for (const b of $$('[data-select-prov]')) {
    b.addEventListener('click', async () => {
      await patchProject({ active_provider: b.dataset.selectProv });
      await renderProvidersTab();
      toast(`Switched model to ${b.dataset.selectProv}`, 'ok');
    });
  }

  for (const b of $$('[data-save-prov]')) {
    b.addEventListener('click', async () => {
      const pid = b.dataset.saveProv;
      const cfg = {};
      for (const inp of $$(`[data-pconf^="${pid}:"]`)) {
        const key = inp.dataset.pconf.split(':')[1];
        cfg[key] = inp.type === 'number' ? Number(inp.value) : inp.value;
      }
      await api(`/api/providers/${pid}`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ config: cfg }),
      });
      toast(`Saved ${pid} settings`, 'ok');
      await renderProvidersTab();
    });
  }

  const gotoRp = $('[data-goto-runpod-tab]');
  if (gotoRp) gotoRp.addEventListener('click', () => switchDrawerTab('runpod'));

  const testH3 = $('[data-test-h3]');
  if (testH3) {
    testH3.addEventListener('click', async () => {
      const ep = $(`[data-pconf="minimax_h3:endpoint_url"]`)?.value || '';
      const res = await api('/api/providers/minimax_h3/test', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ config: { endpoint_url: ep } }),
      });
      toast(res.has_h3_node ? `MiniMax H3 Ready at ${ep}` : (res.note || res.error || 'Not reachable'), res.has_h3_node ? 'ok' : 'err');
    });
  }
}

async function loadRunpodCatalog() {
  if (state.runpodCatalog) {
    updateCostEstimate();
    return;
  }
  try {
    const cat = await api('/api/runpod/catalog');
    state.runpodCatalog = cat;
    const sel = $('#rpGpuSelect');
    sel.innerHTML = '';
    for (const g of cat.gpus || []) {
      const priceStr = g.secure_price_hr ? `$${g.secure_price_hr.toFixed(2)}/hr` : 'quote on launch';
      const opt = document.createElement('option');
      opt.value = g.id;
      opt.textContent = `${g.name} · ${priceStr}`;
      sel.appendChild(opt);
    }
    updateCostEstimate();
  } catch (err) {
    $('#rpCostEstimate').textContent = `Catalog error: ${err.message}`;
  }
}

function updateCostEstimate() {
  const gpuId = $('#rpGpuSelect').value;
  const leaseMin = Number($('#rpLeaseSelect').value) || 60;
  const diskGb = Number($('#rpDiskInput').value) || 180;
  const g = (state.runpodCatalog?.gpus || []).find((x) => x.id === gpuId);
  const diskHr = (diskGb * 0.10) / 720.0;
  if (g?.secure_price_hr) {
    const totalHr = g.secure_price_hr + diskHr;
    const maxLease = totalHr * (leaseMin / 60.0);
    $('#rpCostEstimate').textContent = `$${totalHr.toFixed(3)}/hr ($${g.secure_price_hr.toFixed(2)} GPU + $${diskHr.toFixed(3)} disk) · Max $${maxLease.toFixed(2)} for ${leaseMin}m`;
  } else {
    $('#rpCostEstimate').textContent = `${gpuId || 'GPU'} · ${diskGb} GB disk · ${leaseMin}m auto-stop lease`;
  }
}

async function refreshRunpodOverview({ quiet = false } = {}) {
  try {
    const ov = await api('/api/runpod/overview');
    state.runpodOverview = ov;
    renderRunpodUI(ov);
    renderHeaderAndRail();
    const shouldPoll = ov.bootstrap?.active || (ov.running_count > 0 && !$('#providersModal').hidden);
    clearTimeout(state.runpodPollTimer);
    if (shouldPoll) {
      state.runpodPollTimer = setTimeout(() => refreshRunpodOverview({ quiet: true }), 4500);
    }
  } catch (err) {
    if (!quiet) toast(`RunPod: ${err.message}`, 'err');
  }
}

function renderRunpodUI(ov) {
  const topPill = $('#runpodTopPill');
  const topDot = $('#runpodTopDot');
  const topLabel = $('#runpodTopLabel');
  if (!ov.configured) {
    topDot.className = 'status-dot';
    topLabel.textContent = 'RunPod';
    topPill.classList.remove('burning');
  } else if (ov.running_count > 0) {
    topDot.className = 'status-dot warn';
    topLabel.textContent = `${ov.running_count} GPU · $${ov.active_hourly_usd.toFixed(2)}/hr · $${(ov.balance_usd ?? 0).toFixed(2)}`;
    topPill.classList.add('burning');
  } else {
    topDot.className = `status-dot ${ov.online ? 'ready' : ''}`;
    topLabel.textContent = ov.balance_usd != null ? `RunPod $${ov.balance_usd.toFixed(2)}` : 'RunPod';
    topPill.classList.remove('burning');
  }

  $('#runpodConnNote').textContent = ov.note
    || (ov.online ? `Connected to RunPod v2 · ${ov.running_count} running pod(s)` : (ov.errors?.[0] || 'RunPod offline'));
  $('#rpBalanceVal').textContent = ov.balance_usd != null ? `$${ov.balance_usd.toFixed(2)}` : '—';
  $('#rpBillingMode').textContent = ov.billing_mode || 'RunPod Account';

  const curBurn = Math.max(ov.spend_rate?.current || 0, ov.active_hourly_usd || 0);
  const lim = ov.spend_rate?.limit;
  $('#rpBurnVal').textContent = `$${curBurn.toFixed(2)}/hr`;
  $('#rpLimitLabel').textContent = lim ? `Quota limit $${lim.toFixed(0)}/hr` : 'Quota limit —';
  $('#rpQuotaFill').style.width = lim ? `${Math.min(100, (curBurn / lim) * 100)}%` : '0%';
  $('#rpTodayVal').textContent = `$${(ov.spend_today_usd || 0).toFixed(2)}`;
  $('#rp30dVal').textContent = `$${(ov.spend_30d_usd || 0).toFixed(2)}`;
  $('#rp30dBreak').textContent = `GPU $${(ov.spend_gpu_30d_usd || 0).toFixed(2)} · Disk $${(ov.spend_disk_30d_usd || 0).toFixed(2)}`;

  const boot = ov.bootstrap || {};
  const tun = ov.tunnel || {};
  const bootBox = $('#rpBootstrapBox');
  const showBoot = boot.active || tun.connected || boot.phase === 'ready' || boot.phase === 'error';
  bootBox.hidden = !showBoot;
  if (showBoot) {
    bootBox.classList.toggle('is-error', boot.phase === 'error');
    $('#rpBootSpinner').hidden = !boot.active;
    $('#rpBootTitle').textContent = tun.connected
      ? `MiniMax H3 Tunnel Connected (${tun.endpoint_url})`
      : `MiniMax H3 Setup · ${boot.phase}`;
    $('#rpBootMsg').textContent = boot.message || (tun.connected ? `Encrypted SSH tunnel active to pod ${tun.pod_id}` : '');
    $('#rpUseH3NowBtn').hidden = !(tun.connected || boot.phase === 'ready');
    $('#rpDisconnectTunnelBtn').hidden = !tun.connected;
    if (boot.logs) {
      $('#rpBootLogs').hidden = false;
      $('#rpBootLogs').textContent = boot.logs;
    } else {
      $('#rpBootLogs').hidden = true;
    }
  }

  const pods = ov.pods || [];
  $('#rpPodCountBadge').textContent = `${pods.length} pod${pods.length === 1 ? '' : 's'}`;
  const list = $('#runpodPodsList');
  if (!pods.length) {
    list.innerHTML = '<div class="muted-xs">No pods on your RunPod account. Pick a GPU above to launch one for MiniMax H3.</div>';
    return;
  }
  list.innerHTML = '';
  for (const pod of pods) {
    const isRunning = pod.status === 'RUNNING';
    const isTunneled = tun.connected && tun.pod_id === pod.id;
    const row = document.createElement('div');
    row.className = `runpod-row ${isRunning ? 'is-running' : ''}`;
    const canStart = pod.actions.includes('start');
    const canStop = pod.actions.includes('stop');
    const leaseSelMin = Number($('#rpLeaseSelect')?.value) || 60;
    const leaseNote = pod.remaining_min != null ? ` · Auto-stop in ${pod.remaining_min}m` : '';
    const sessionNote = isRunning ? ` · Up ${pod.elapsed_min}m (~$${pod.est_session_usd.toFixed(2)})` : '';
    row.innerHTML = `
      <div class="row-between">
        <div>
          <strong>${pod.name}</strong>
          <span class="mini-badge ${isRunning ? 'ok' : ''}">${pod.status}</span>
          ${isTunneled ? '<span class="mini-badge accent">H3 Tunneled</span>' : ''}
        </div>
        <span class="mono muted-xs">$${pod.cost_per_hr.toFixed(2)}/hr + $${pod.disk_per_hr.toFixed(3)}/hr disk</span>
      </div>
      <div class="muted-xs">${pod.gpu} (${pod.gpu_memory_gb || '?'} GB) · ${pod.datacenter} · ${pod.disk_gb} GB disk${sessionNote}${leaseNote}</div>
      <div class="runpod-row-actions">
        ${canStart ? `<button class="btn btn-sm btn-ok" data-rp-act="start" data-rp-id="${pod.id}">▶ Start (${leaseSelMin}m lease)</button>` : ''}
        ${isRunning ? `<button class="btn btn-sm btn-primary" data-rp-boot="${pod.id}">⚡ Bootstrap H3 + Connect</button>` : ''}
        ${isRunning && pod.ssh_ready ? `<button class="btn btn-sm btn-accent" data-rp-tunnel="${pod.id}">🔗 Connect Tunnel</button>` : ''}
        ${isRunning && pod.ssh_ready ? `<button class="btn btn-sm" data-rp-logs="${pod.id}">Logs</button>` : ''}
        ${canStop ? `<button class="btn btn-sm" data-rp-act="stop" data-rp-id="${pod.id}">⏸ Stop</button>` : ''}
        <button class="btn btn-sm btn-danger" data-rp-act="terminate" data-rp-id="${pod.id}">✕ Terminate</button>
      </div>
    `;
    list.appendChild(row);
  }

  for (const b of $$('[data-rp-act]')) {
    b.addEventListener('click', async () => {
      const act = b.dataset.rpAct;
      const pid = b.dataset.rpId;
      if (act === 'terminate' && !window.confirm(`Permanently terminate pod ${pid}? Its ephemeral disk will be deleted and billing will stop.`)) {
        return;
      }
      const lease = Number($('#rpLeaseSelect').value) || 60;
      try {
        await api(`/api/runpod/pods/${encodeURIComponent(pid)}/action`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ action: act, lease_minutes: lease }),
        });
        toast(`Pod ${pid}: ${act} requested`, 'ok');
        await refreshRunpodOverview();
        await renderProvidersTab();
      } catch (err) {
        toast(err.message, 'err');
      }
    });
  }
  for (const b of $$('[data-rp-boot]')) {
    b.addEventListener('click', async () => {
      try {
        await api(`/api/runpod/pods/${encodeURIComponent(b.dataset.rpBoot)}/bootstrap`, { method: 'POST' });
        toast('Started MiniMax H3 bootstrap on pod — watching logs…', 'ok');
        refreshRunpodOverview();
      } catch (err) {
        toast(err.message, 'err');
      }
    });
  }
  for (const b of $$('[data-rp-tunnel]')) {
    b.addEventListener('click', async () => {
      try {
        const res = await api(`/api/runpod/pods/${encodeURIComponent(b.dataset.rpTunnel)}/tunnel`, { method: 'POST' });
        await patchProject({ active_provider: 'minimax_h3' });
        toast(
          res.health?.has_h3_node
            ? `Connected! MiniMax H3 ready at ${res.tunnel.endpoint_url}`
            : `Tunnel open at ${res.tunnel.endpoint_url} (click Bootstrap H3 if ComfyUI isn't running yet)`,
          res.health?.has_h3_node ? 'ok' : 'info'
        );
        await refreshRunpodOverview();
        await renderProvidersTab();
      } catch (err) {
        toast(err.message, 'err');
      }
    });
  }
  for (const b of $$('[data-rp-logs]')) {
    b.addEventListener('click', async () => {
      $('#rpLogsWrap').hidden = false;
      $('#rpPodLogsPre').textContent = 'Fetching GPU & setup logs over SSH…';
      try {
        const res = await api(`/api/runpod/pods/${encodeURIComponent(b.dataset.rpLogs)}/logs`);
        $('#rpPodLogsPre').textContent = res.logs || '(No logs yet)';
      } catch (err) {
        $('#rpPodLogsPre').textContent = `Could not fetch logs: ${err.message}`;
      }
    });
  }
}

// ---------- Event Bindings ----------

function bindEvents() {
  // Stage stepper
  for (const btn of $$('#stageNav .stage-btn')) {
    btn.addEventListener('click', () => switchStage(btn.dataset.stage));
  }

  // Rail tabs & shortcuts
  for (const tab of $$('.rail-tab')) {
    tab.addEventListener('click', () => switchRailTab(tab.dataset.rail));
  }
  $('#jumpToDnaBtn').addEventListener('click', () => switchRailTab('dna'));
  $('#jumpToRefsBtn').addEventListener('click', () => switchRailTab('refs'));
  $('#insertVarSelect').addEventListener('change', (e) => {
    if (e.target.value) {
      insertToken(e.target.value);
      e.target.value = '';
    }
  });
  $('#deleteProjectBtn').addEventListener('click', async () => {
    if (!state.project) return;
    if (!window.confirm(`Delete "${state.project.title}" and all its rolls permanently?`)) return;
    try {
      const deadId = state.project.id;
      await api(`/api/projects/${encodeURIComponent(deadId)}`, { method: 'DELETE' });
      toast(`Deleted ${state.project.title}`);
      await refreshProjectsList();
      if (state.projects.length) {
        await loadProject(state.projects[0].id);
      } else {
        const created = await api('/api/projects', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ title: 'New Character', preset_id: 'blank_slate' }),
        });
        await loadProject(created.id);
      }
    } catch (err) {
      toast(err.message, 'err');
    }
  });

  // Unified Model Switcher Popover
  $('#modelSwitcherBtn').addEventListener('click', (e) => {
    e.stopPropagation();
    toggleModelPopover();
  });
  document.addEventListener('click', (e) => {
    if (!e.target.closest('.model-switcher-wrap')) toggleModelPopover(false);
  });
  $('#openAllProvidersBtn').addEventListener('click', () => openProvidersDrawer('providers'));
  $('#popoverRunpodBtn').addEventListener('click', () => openProvidersDrawer('runpod'));
  $('#runpodTopPill').addEventListener('click', () => openProvidersDrawer('runpod'));
  $('#skipToTurnaroundBtn').addEventListener('click', () => switchStage('turnaround'));

  // Providers & RunPod Drawer
  $('#closeProvidersBtn').addEventListener('click', () => {
    $('#providersModal').hidden = true;
    clearTimeout(state.runpodPollTimer);
  });
  for (const t of $$('.drawer-tab')) {
    t.addEventListener('click', () => switchDrawerTab(t.dataset.drawerTab));
  }
  $('#refreshRunpodBtn').addEventListener('click', () => refreshRunpodOverview());
  $('#rpGpuSelect').addEventListener('change', updateCostEstimate);
  $('#rpLeaseSelect').addEventListener('change', () => {
    updateCostEstimate();
    if (state.runpodOverview) renderRunpodUI(state.runpodOverview);
  });
  $('#rpDiskInput').addEventListener('input', updateCostEstimate);
  $('#rpCloseLogsBtn').addEventListener('click', () => { $('#rpLogsWrap').hidden = true; });
  $('#rpUseH3NowBtn').addEventListener('click', async () => {
    await patchProject({ active_provider: 'minimax_h3' });
    $('#providersModal').hidden = true;
    toast('Active model set to MiniMax H3 Image (RunPod)', 'ok');
  });
  $('#rpDisconnectTunnelBtn').addEventListener('click', async () => {
    await api('/api/runpod/tunnel', { method: 'DELETE' });
    toast('Closed SSH tunnel');
    refreshRunpodOverview();
  });
  $('#rpLaunchBtn').addEventListener('click', async () => {
    const gpuId = $('#rpGpuSelect').value;
    const dcId = $('#rpDcSelect').value;
    const leaseMin = Number($('#rpLeaseSelect').value) || 60;
    const diskGb = Number($('#rpDiskInput').value) || 180;
    const autoBoot = $('#rpAutoBootCheck').checked;
    const est = $('#rpCostEstimate').textContent;
    if (!window.confirm(`Rent a billable RunPod GPU?\n\n${gpuId} in ${dcId}\n${est}\n\nPod will automatically stop after ${leaseMin} min.`)) {
      return;
    }
    try {
      $('#rpLaunchBtn').disabled = true;
      const res = await api('/api/runpod/pods', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          gpu_id: gpuId,
          datacenter_id: dcId,
          lease_minutes: leaseMin,
          disk_gb: diskGb,
          auto_bootstrap: autoBoot,
        }),
      });
      toast(`Launched ${res.pod.name} (${res.pod.gpu})`, 'ok');
      await refreshRunpodOverview();
    } catch (err) {
      toast(err.message, 'err');
    } finally {
      $('#rpLaunchBtn').disabled = false;
    }
  });

  // Project select + New character
  $('#projectSelect').addEventListener('change', (e) => loadProject(e.target.value));
  $('#newCharBtn').addEventListener('click', () => {
    $('#newCharName').value = '';
    $('#newCharModal').hidden = false;
    $('#newCharName').focus();
  });
  $('#closeNewCharBtn').addEventListener('click', () => { $('#newCharModal').hidden = true; });
  $('#cancelNewCharBtn').addEventListener('click', () => { $('#newCharModal').hidden = true; });
  $('#confirmNewCharBtn').addEventListener('click', async () => {
    const title = $('#newCharName').value.trim();
    if (!title) return toast('Enter a character name', 'err');
    try {
      const created = await api('/api/projects', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ title, preset_id: $('#newCharPreset').value }),
      });
      $('#newCharModal').hidden = true;
      await loadProject(created.id);
      toast(`Created ${created.title}`, 'ok');
    } catch (err) {
      toast(err.message, 'err');
    }
  });

  // Composer controls
  for (const b of $$('#framingSeg button')) {
    b.addEventListener('click', () => {
      state.framing = b.dataset.framing;
      for (const x of $$('#framingSeg button')) x.classList.toggle('active', x === b);
      renderHeaderAndRail();
      if ($('#compiledDetails').open) refreshCompiledPrompt();
    });
  }
  for (const b of $$('#wardrobeFramingSeg button')) {
    b.addEventListener('click', () => {
      state.wardrobeFraming = b.dataset.wframe;
      for (const x of $$('#wardrobeFramingSeg button')) x.classList.toggle('active', x === b);
    });
  }
  const onQualityChange = (val) => {
    state.quality = val;
    $('#qualitySelect').value = val;
    $('#turnQualitySelect').value = val;
    renderHeaderAndRail();
  };
  $('#qualitySelect').addEventListener('change', (e) => onQualityChange(e.target.value));
  $('#turnQualitySelect').addEventListener('change', (e) => onQualityChange(e.target.value));

  $('#seedLockBtn').addEventListener('click', () => patchProject({ seed_locked: !state.project.seed_locked }));
  $('#seedRandBtn').addEventListener('click', () => {
    const s = Math.floor(100000 + Math.random() * 899999999);
    $('#seedInput').value = s;
    patchProject({ seed: s });
  });
  $('#seedInput').addEventListener('change', (e) => patchProject({ seed: Number(e.target.value) || 12345 }));

  const onPoseChange = (val) => patchProject({ active_pose: val });
  $('#poseSelect').addEventListener('change', (e) => onPoseChange(e.target.value));
  $('#turnPoseSelect').addEventListener('change', (e) => onPoseChange(e.target.value));

  const onGuideChange = (val) => patchProject({ guide_style: val }).then(() => renderTurnaround());
  $('#guideStyleSelect').addEventListener('change', (e) => onGuideChange(e.target.value));
  $('#turnGuideStyleSelect').addEventListener('change', (e) => onGuideChange(e.target.value));

  $('#positiveInput').addEventListener('input', () => scheduleProjectSave(() => ({ positive_template: $('#positiveInput').value })));
  $('#negativeInput').addEventListener('input', () => scheduleProjectSave(() => ({ negative_prompt: $('#negativeInput').value })));

  $('#refreshCompileBtn').addEventListener('click', (e) => {
    e.preventDefault();
    $('#compiledDetails').open = true;
    refreshCompiledPrompt();
  });
  $('#compiledDetails').addEventListener('toggle', () => {
    if ($('#compiledDetails').open) refreshCompiledPrompt();
  });
  $('#refreshTurnCompileBtn').addEventListener('click', (e) => {
    e.preventDefault();
    $('#turnCompiledDetails').open = true;
    refreshTurnCompiledPrompt();
  });
  $('#turnCompiledDetails').addEventListener('toggle', () => {
    if ($('#turnCompiledDetails').open) refreshTurnCompiledPrompt();
  });

  // Character DNA inputs
  for (const el of $$('[data-dna]')) {
    el.addEventListener('input', () => {
      scheduleProjectSave(() => {
        const dna = {};
        for (const inp of $$('[data-dna]')) {
          dna[inp.dataset.dna] = inp.type === 'number' ? Number(inp.value) : inp.value;
        }
        return { dna };
      });
    });
  }

  // Reference uploads
  const uploadFiles = async (files) => {
    const role = $('#refRoleSelect').value;
    for (const file of files) {
      const fd = new FormData();
      fd.append('file', file);
      fd.append('role', role);
      fd.append('label', file.name.replace(/\.[^.]+$/, ''));
      await api(`/api/projects/${encodeURIComponent(state.project.id)}/references`, { method: 'POST', body: fd });
    }
    await loadProject(state.project.id);
    toast(`Added ${files.length} reference image(s)`, 'ok');
  };
  $('#refFileInput').addEventListener('change', (e) => {
    if (e.target.files?.length) uploadFiles(Array.from(e.target.files));
    e.target.value = '';
  });
  const dz = $('#refDropZone');
  dz.addEventListener('dragover', (e) => { e.preventDefault(); dz.classList.add('dragover'); });
  dz.addEventListener('dragleave', () => dz.classList.remove('dragover'));
  dz.addEventListener('drop', (e) => {
    e.preventDefault();
    dz.classList.remove('dragover');
    if (e.dataTransfer.files?.length) uploadFiles(Array.from(e.dataTransfer.files));
  });

  // Stage 1: Explore Rolls & Compare Mode
  const rollExplore = (count) => runGeneration({
    stage: 'explore',
    framing: state.framing,
    views: ['front'],
    count,
    quality_tier: state.quality,
    seed: Number($('#seedInput').value) || state.project.seed,
    seed_locked: state.project.seed_locked,
    seed_mode: 'increment',
    use_pose_guide: $('#usePoseGuideToggle').checked,
    custom_positive: $('#positiveInput').value,
    custom_negative: $('#negativeInput').value,
  });
  $('#roll1Btn').addEventListener('click', () => rollExplore(1));
  $('#roll2Btn').addEventListener('click', () => rollExplore(2));
  $('#roll4Btn').addEventListener('click', () => rollExplore(4));
  $('#emptyRoll1Btn').addEventListener('click', () => rollExplore(1));
  $('#emptyRoll4Btn').addEventListener('click', () => rollExplore(4));
  for (const b of $$('#exploreFilterSeg button')) {
    b.addEventListener('click', () => {
      state.exploreFilter = b.dataset.filter;
      for (const x of $$('#exploreFilterSeg button')) x.classList.toggle('active', x === b);
      renderExplore();
    });
  }
  $('#compareModeBtn').addEventListener('click', () => {
    state.compareMode = !state.compareMode;
    state.compareIds = [];
    renderExplore();
  });
  $('#cancelCompareBtn').addEventListener('click', () => {
    state.compareMode = false;
    state.compareIds = [];
    renderExplore();
  });
  $('#openCompareNowBtn').addEventListener('click', openCompareModal);
  $('#closeCompareBtn').addEventListener('click', () => { $('#compareModal').hidden = true; });

  // Stage 2: Confirm High-Res & Zoom/Pan
  const runConfirm = (tier) => runGeneration({
    stage: 'confirm',
    framing: state.framing,
    views: ['front'],
    count: 1,
    quality_tier: tier,
    seed: Number($('#seedInput').value) || state.project.seed,
    seed_locked: true,
    parent_id: state.selectedGenId,
    use_pose_guide: $('#usePoseGuideToggle').checked,
    custom_positive: $('#positiveInput').value,
    custom_negative: $('#negativeInput').value,
  });
  $('#confirm2kBtn').addEventListener('click', () => runConfirm('confirm'));
  $('#confirm4kBtn').addEventListener('click', () => runConfirm('master'));
  $('#confirmResetZoom').addEventListener('click', resetConfirmZoom);
  for (const b of $$('#confirmCropBtns button')) {
    b.addEventListener('click', () => setConfirmCrop(b.dataset.crop));
  }
  $('#lockHeroFrontBtn').addEventListener('click', async () => {
    if (!state.selectedGenId) return toast('Select or render a take first', 'err');
    await patchGeneration(state.selectedGenId, { pin_hero_front: true });
    toast('Locked Hero Front & seed!', 'ok');
  });
  $('#goToWardrobeBtn').addEventListener('click', () => switchStage('wardrobe'));

  const cv = $('#confirmViewport');
  let draggingConfirm = false;
  let dragStart = { x: 0, y: 0 };
  cv.addEventListener('wheel', (e) => {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.15 : 0.87;
    state.confirmZoom = Math.max(0.6, Math.min(8, state.confirmZoom * factor));
    applyConfirmTransform();
  }, { passive: false });
  cv.addEventListener('pointerdown', (e) => {
    draggingConfirm = true;
    dragStart = { x: e.clientX - state.confirmPan.x, y: e.clientY - state.confirmPan.y };
  });
  window.addEventListener('pointermove', (e) => {
    if (!draggingConfirm) return;
    state.confirmPan = { x: e.clientX - dragStart.x, y: e.clientY - dragStart.y };
    applyConfirmTransform();
  });
  window.addEventListener('pointerup', () => { draggingConfirm = false; });

  // Stage 3: Wardrobe & Hair
  const collectLookPayload = () => ({
    name: $('#lookNameInput').value.trim() || `Look ${state.project.looks.length + 1}`,
    hair_style: $('#lookHairStyle').value.trim(),
    hair_color: $('#lookHairColor').value.trim(),
    facial_hair: $('#lookFacialHair').value.trim() || 'none',
    outfit: $('#lookOutfit').value.trim(),
    footwear: $('#lookFootwear').value.trim(),
    accessories: $('#lookAccessories').value.trim() || 'none',
  });
  const ensureActiveLookSaved = async () => {
    const lkId = state.project.active_look_id;
    if (!lkId) {
      const created = await api(`/api/projects/${encodeURIComponent(state.project.id)}/looks`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(collectLookPayload()),
      });
      await loadProject(state.project.id);
      return created.id;
    }
    await api(`/api/projects/${encodeURIComponent(state.project.id)}/looks/${lkId}`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(collectLookPayload()),
    });
    await loadProject(state.project.id);
    return lkId;
  };
  $('#newLookBtn').addEventListener('click', async () => {
    const created = await api(`/api/projects/${encodeURIComponent(state.project.id)}/looks`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        name: `Look ${state.project.looks.length + 1}`,
        hair_style: '',
        hair_color: '',
        facial_hair: 'none',
        outfit: '',
        footwear: '',
        accessories: 'none',
      }),
    });
    await loadProject(state.project.id);
    toast(`Created "${created.name}"`, 'ok');
  });
  $('#saveLookBtn').addEventListener('click', async () => {
    await ensureActiveLookSaved();
    toast('Look saved', 'ok');
  });
  const rollWardrobe = async (count) => {
    const lookId = await ensureActiveLookSaved();
    return runGeneration({
      stage: 'wardrobe',
      framing: state.wardrobeFraming,
      views: ['front'],
      count,
      quality_tier: state.quality === 'draft' ? 'confirm' : state.quality,
      look_id: lookId,
      seed: state.project.seed,
      seed_locked: state.project.seed_locked,
      use_pose_guide: false,
    });
  };
  $('#rollLookBtn').addEventListener('click', () => rollWardrobe(1));
  $('#rollLook2Btn').addEventListener('click', () => rollWardrobe(2));
  $('#goToTurnaroundBtn').addEventListener('click', () => switchStage('turnaround'));

  // Stage 4: 10-Point Rotation
  for (const b of $$('#coverageCards .cov-card')) {
    b.addEventListener('click', () => patchProject({ active_coverage: b.dataset.cov }));
  }
  for (const b of $$('#turnChannelSeg button')) {
    b.addEventListener('click', () => {
      state.turnChannel = b.dataset.ch;
      for (const x of $$('#turnChannelSeg button')) x.classList.toggle('active', x === b);
      renderTurnaround();
    });
  }
  $('#guideOpacity').addEventListener('input', (e) => {
    state.guideOpacity = Number(e.target.value);
    $('#guideOpacityOut').textContent = `${state.guideOpacity}%`;
    renderTurnaround();
  });

  // Compact Turntable Orbit Bar buttons
  $('#orbitPrevBtn').addEventListener('click', () => stepOrbit(-1));
  $('#orbitNextBtn').addEventListener('click', () => stepOrbit(1));
  $('#orbitAboveBtn').addEventListener('click', () => { state.activeTurnView = 'above'; renderTurnaround(); });
  $('#orbitBelowBtn').addEventListener('click', () => { state.activeTurnView = 'below'; renderTurnaround(); });

  const tv = $('#turntableViewport');
  let orbitDrag = false;
  let orbitStartX = 0;
  tv.addEventListener('pointerdown', (e) => { orbitDrag = true; orbitStartX = e.clientX; });
  window.addEventListener('pointermove', (e) => {
    if (!orbitDrag || !state.bootstrap) return;
    const dx = e.clientX - orbitStartX;
    if (Math.abs(dx) >= 42) {
      stepOrbit(dx > 0 ? 1 : -1);
      orbitStartX = e.clientX;
    }
  });
  window.addEventListener('pointerup', () => { orbitDrag = false; });

  const runTurnViews = (views, retryNote = '') => runGeneration({
    stage: 'turnaround',
    framing: 'full_body',
    views,
    count: 1,
    quality_tier: state.quality === 'draft' ? 'confirm' : state.quality,
    seed: state.project.seed,
    seed_locked: true,
    pose_preset: state.project.active_pose,
    coverage_mode: state.project.active_coverage,
    guide_style: state.project.guide_style,
    use_pose_guide: true,
    retry_note: retryNote,
  });
  $('#runWave1Btn').addEventListener('click', () => runTurnViews(['front', 'back', 'west', 'east']));
  $('#runWave2Btn').addEventListener('click', () => runTurnViews(['front_west', 'front_east', 'back_west', 'back_east', 'above', 'below']));
  $('#runAll10Btn').addEventListener('click', () => runTurnViews(state.bootstrap.views_10.map((v) => v.id)));
  $('#rerollAngleBtn').addEventListener('click', () => runTurnViews([state.activeTurnView], $('#angleRetryNote').value.trim()));
  $('#goToHandoffBtn').addEventListener('click', () => switchStage('handoff'));
  $('#runMapsBtn').addEventListener('click', async () => {
    try {
      const res = await api(`/api/projects/${encodeURIComponent(state.project.id)}/maps`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ views: [], provider_id: state.project.active_provider }),
      });
      watchJob(res.job);
    } catch (err) {
      toast(err.message, 'err');
    }
  });

  // Stage 5: 3D Export
  $('#exportSculptBtn').addEventListener('click', async () => {
    try {
      const res = await api(`/api/projects/${encodeURIComponent(state.project.id)}/export-sculpt`, { method: 'POST' });
      const box = $('#exportResultBox');
      box.hidden = false;
      box.innerHTML = `
        <strong>✓ Exported 3D Sculpt Package (${res.views_completed}/${res.views_total} views)</strong>
        <div>Saved to <code>${res.export_dir}</code></div>
        <div class="muted-xs" style="margin-top:6px;">Includes <code>views/</code>, <code>guides/</code>, <code>maps/</code>, <code>cameras.json</code>, <code>recipe.json</code>, and <code>sculpt_package.json</code>.</div>
      `;
      toast('Sculpt package exported!', 'ok');
    } catch (err) {
      toast(err.message, 'err');
    }
  });

  // Inspect Modal actions
  $('#closeInspectBtn').addEventListener('click', () => { $('#inspectModal').hidden = true; });
  $('#inspectStarBtn').addEventListener('click', async () => {
    const g = getGen(state.inspectGenId);
    if (!g) return;
    await patchGeneration(g.id, { starred: !g.starred });
    openInspectModal(g.id);
  });
  $('#inspectLockSeedBtn').addEventListener('click', async () => {
    const g = getGen(state.inspectGenId);
    if (!g) return;
    await patchProject({ seed: g.seed, seed_locked: true });
    toast(`Locked seed ${g.seed}`, 'ok');
  });
  $('#inspectPromoteConfirmBtn').addEventListener('click', async () => {
    const g = getGen(state.inspectGenId);
    if (!g) return;
    state.selectedGenId = g.id;
    await patchProject({ seed: g.seed, seed_locked: true });
    $('#inspectModal').hidden = true;
    switchStage('confirm');
  });
  $('#inspectHeroBtn').addEventListener('click', async () => {
    const g = getGen(state.inspectGenId);
    if (!g) return;
    await patchGeneration(g.id, { pin_hero_front: true });
    toast('Pinned as Hero Front!', 'ok');
    $('#inspectModal').hidden = true;
  });
  $('#inspectDeleteBtn').addEventListener('click', async () => {
    const g = getGen(state.inspectGenId);
    if (!g) return;
    await api(`/api/projects/${encodeURIComponent(state.project.id)}/generations/${encodeURIComponent(g.id)}`, { method: 'DELETE' });
    $('#inspectModal').hidden = true;
    await loadProject(state.project.id);
    toast('Deleted roll');
  });

  // Keyboard shortcuts
  window.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      toggleModelPopover(false);
      $('#inspectModal').hidden = true;
      $('#compareModal').hidden = true;
      $('#newCharModal').hidden = true;
      $('#providersModal').hidden = true;
      return;
    }
    if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') {
      e.preventDefault();
      const prov = getProviderMeta(state.project?.active_provider);
      if (!prov?.status?.ready) {
        toast(`${prov?.name || 'Selected model'} isn't ready yet — start its GPU or configure credentials first.`, 'err');
        return;
      }
      if (state.stage === 'explore') rollExplore(4);
      else if (state.stage === 'confirm') runConfirm('confirm');
      else if (state.stage === 'wardrobe') rollWardrobe(1);
      else if (state.stage === 'turnaround') runTurnViews([state.activeTurnView], $('#angleRetryNote').value.trim());
      return;
    }
    const inInput = ['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement?.tagName);
    if (inInput) return;
    if (state.stage === 'turnaround' && (e.key === 'ArrowLeft' || e.key === 'ArrowRight')) {
      e.preventDefault();
      stepOrbit(e.key === 'ArrowRight' ? 1 : -1);
    }
  });
}

function stepOrbit(dir) {
  const ring = state.bootstrap?.orbit_ring || [];
  if (!ring.length) return;
  const curIdx = Math.max(0, ring.indexOf(state.activeTurnView));
  state.activeTurnView = ring[(curIdx + dir + ring.length) % ring.length];
  renderTurnaround();
}

init().catch((err) => {
  console.error(err);
  toast(`Failed to load Playground: ${err.message}`, 'err');
});
