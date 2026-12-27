# Character Creation Playground — Resume Handoff

**Status:** Working local studio on `main` (`http://127.0.0.1:5210`), tested offline (`tests/test_playground.py`, 6/6 passing) and verified in a live browser across all 5 stages plus read-only live RunPod v2 account/catalog reads. Ready for live generation trials and further UX/workflow polish.

---

## 1. Quick Resume Commands

```sh
# Launch the Character Creation Playground locally (binds 127.0.0.1:5210)
.venv/bin/python -m thrum_pipeline.playground

# Run the offline unit & API test suite (zero paid API or RunPod spend)
THRUM_OFFLINE=1 .venv/bin/python -m unittest tests/test_playground.py -v

# Run viewer JS test suite
npm test
```

**Local workspace data (all gitignored under `workspace/`):**
- Projects, receipts, uploaded references, and generations: `workspace/playground/<character_id>/`
- Local RunPod SSH keypair (`id_ed25519`, `chmod 600`) & `known_hosts`: `workspace/playground/_runpod/`
- Saved provider settings (custom URLs, steps, sampler): `workspace/playground/_providers.json`
- Exported 3D sculpt handoff packages: `workspace/sculpt-ready/<character_id>/`

---

## 2. Architecture Map

| File | Responsibility |
| --- | --- |
| `thrum_pipeline/playground/models.py` | Data models (`CharacterProject`, `CharacterDNA`, `LookPreset`, `ReferenceAsset`, `GenerationRecord`), canonical 10-view turntable specs (`VIEWS_10`, `ORBIT_RING_ORDER`), pose presets, coverage modes, and starter templates (`blank_slate` default). |
| `thrum_pipeline/playground/prompt_engine.py` | Prompt-first compiler that takes the user's landed Concept prompt and weaves optional persistent Variables, Looks (Stages 3 & Clothed Stage 4), provider-specific reference bindings (MiniMax H3 `<Picture N>` / `<Subject 1>` vs. Nano Banana `Image N`), Wave 1→2 two-angle bracketing, and native vs. woven negative prompts. |
| `thrum_pipeline/playground/providers.py` | Pluggable `ImageProvider` adapters: `nano_banana` (`gemini-nano-banana-3` + Normal/Depth perception maps), `minimax_h3` (zero-node-graph ComfyUI API graph compiler using `proof/83-body/h3-models.json`), `openai_imagegen` (`gpt-image-1`), `custom_http`, and `mock_studio` (offline dry-run preview using real MakeHuman 10-view silhouettes). |
| `thrum_pipeline/playground/runpod_client.py` | RunPod REST v2 client (`https://api.runpod.io/v2`) for live prepaid balance (`billing/balance`), spend-rate limits (`account/limits`), today/30d billing (`billing`), H3-capable GPU catalog (`catalog/gpus`), bounded pod create with server-side `stopAt` lease, start/stop/restart/terminate (`POST pods/{id}/action`, `DELETE pods/{id}`), remote pinned ComfyUI + MiniMax H3 weight bootstrapper, live SSH log tailing, and managed encrypted SSH tunnel (`127.0.0.1:18188 -> pod 127.0.0.1:8188`). |
| `thrum_pipeline/playground/storage.py` | Atomic PNG + JSON provenance persistence, reference upload normalization, MakeHuman pose guide resolution (`mono_*`, `stick_*`, `guide_*`), holdout enforcement (`sanaa`/`lev`), and `export_sculpt_package()`. |
| `thrum_pipeline/playground/server.py` | FastAPI backend, async job queue (`ThreadPoolExecutor`), silhouette IoU QC check against `guide_<view>_mask.png`, RunPod & perception map endpoints, and static asset serving. |
| `web/playground.{html,css,js}` | 5-stage dark-studio UI (`1 Concept` → `2 High-Res` → `3 Looks` → `4 10-Pt Turnaround` → `5 3D Export`), unified top-right `MODEL` popover + `RunPod` balance/burn pill, context-aware left rail per stage, side-by-side 2-roll comparison, 1:1 High-Res zoom/pan loupe, 360° turntable + 2×5 contact sheet, and RunPod GPU Control Center drawer. |
| `tests/test_playground.py` | Offline unit & FastAPI integration tests covering holdout guards, prompt compilation, H3 ComfyUI graph building, blank-slate-to-10-pt flow, full 5-stage export, and RunPod summary math. |

---

## 3. UX & Information Model Decisions (Don't Regress These!)

These were iterated directly with the user — preserve them when extending the Playground:

1. **Blank-slate, prompt-first Stage 1 (`Concept`)**:
   - Creating a new character defaults to **Blank Slate** (`0` pre-baked Looks, `0` pre-filled variables, empty `PROMPT` textarea).
   - Never put a `"Select a Look"` dropdown or forced pre-filled Character DNA card above the prompt box in Stage 1.
   - Optional persistent character traits live in the **`Variables`** tab and stay hidden on Stage 1 until the user fills any in.
   - Whatever prompt the user lands on in Concept/High-Res automatically feeds into Stage 4's 10-point turnaround (overriding hair/clothing cleanly when a hairless sculpt coverage mode is chosen).
2. **One unified Model Switcher, zero patronizing banners**:
   - Model selection lives in ONE top-right **MODEL** pill + compact non-scrolling popover grouped cleanly into **Image Models** (`Nano Banana 3`, `MiniMax H3`), **Needs Configuration** (`OpenAI`, `Custom HTTP`), and **Dry-Run / Testing** (`Studio Simulator`).
   - Never show a banner suggesting `"Use Nano Banana Instead"` when the user selects MiniMax H3.
   - When the active model is not ready (e.g., MiniMax H3 GPU stopped or API key missing), **disable** Generate buttons + `⌘↵` and surface the direct contextual prerequisite right above the footer (`▶ Start NVIDIA A40 (60m)` / `Launch GPU Pod…` / `Configure Provider…`).
3. **Honest, stage-adapted controls**:
   - Portrait framing hides full-body Pose options and never attaches a full-body pose guide on the backend.
   - Resolution labels dynamically match active framing (`1024×1024` Portrait vs. `768×1152` Full Body on H3; `1:1` vs. `2:3` on Nano Banana).
   - Stage 2 (`High-Res`) hides the redundant Resolution dropdown; its two footer buttons dynamically reflect the active provider's real `confirm` and `master` presets.
   - Stage 3 (`Looks`) has its own `Portrait (Hair)` / `Full Body (Outfit)` framing toggle and handles `0` looks cleanly (`CREATE FIRST LOOK`).
   - Stage 5 (`3D Export`) hides the left rail for a clean full-width dashboard with clickable jump buttons on incomplete checklist items.
4. **Safety & Provenance Guardrails**:
   - Never commit anything under `workspace/playground/` or `.env`; never copy `.env` or API keys to a RunPod pod.
   - Every RunPod pod creation or start sets a server-side `stopAt` safety lease (15–360 min).
   - Reserved holdouts (`sanaa`, `lev`) remain strictly blocked.

---

## 4. What Is Verified vs. Next Steps on Resume

**Verified so far:**
- Full 5-stage offline workflow end-to-end (`mock_studio` + unit tests `6/6` passing + `npm test` `195/195` passing).
- Live read-only RunPod REST v2 integration confirmed against `api.runpod.io/v2`: live prepaid balance, active burn vs. hourly spend-rate limit, today/30-day GPU+disk spend, 20-GPU live catalog pricing, and existing stopped pod listing (`orla-turn-cdb5a5e6b1e7`, `EXITED` — zero pods running at pause time).
- Live browser verification of blank-slate creation, grouped Model Switcher, contextual H3 footer readiness, Side-by-Side Compare, anchor cards, 2×5 contact sheet, and RunPod Control Center.

**Untested live / good next steps when resuming:**
1. **Live Nano Banana 3 trial**: Create a fresh Blank Slate character in the UI and run a real 4× Draft Concept roll → 2K/4K Confirm → Lock Hero → Look test → 10-point Cobalt Pigment turnaround + Normal/Depth maps.
2. **Live RunPod MiniMax H3 end-to-end trial**: Launch or start an A40 pod from the RunPod drawer, verify remote `bootstrap_h3.py` progress/logs, SSH tunnel on `127.0.0.1:18188`, 6-step LCM Concept roll + Wave 1→2 10-point turnaround, and clean pod termination.
3. **Separate Hairless vs. Clothed turnaround slots** (if needed): Currently `turnaround_slots` stores one active 10-view set per character; splitting `sculpt_slots` (hairless) and `lookbook_slots` (clothed) would let a user keep both 10-point sheets simultaneously without overwriting.
4. **Direct 1-click trigger from Stage 5 (`3D Export`) to the sculpt solver**: Currently exports `workspace/sculpt-ready/<id>/` cleanly; wiring an optional button to invoke the GNM/MakeHuman sculpt pipeline directly from that exported folder is the natural next bridge.
