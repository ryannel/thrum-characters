# Working in Thrum

Read [vision.md](vision.md) first. It is the authoritative guide for what we are
building, our quality and motion bars, the asset-versus-engine physics boundary,
our licensing and provenance rules, and how we prove capabilities.

Apply the `prompting-agents` skill before you hand a prompt to another agent.
Use `thrum-sculpt-build` when building or debugging static sculpts, and
`thrum-visual-inspection` before reporting any sculpt, reference map, or viewer
build as ready.

## How we build

- **Start with people; stay loyal to the outcome.** Digital humans are our first
  production focus. Existing code under `pipeline/`, `web/`, `thrum.py`, and
  `proof/` — including the earlier portrait-head workflow documented in
  `docs/build.md`, `docs/faces.md`, and `docs/hair.md` — is prior work and
  comparison history. Reuse whatever helps and replace any stage when a better
  method wins on evidence.
- **Prove transfer with development and holdout sets.** Develop across a varied
  development set, freeze the method, and test transfer on held-out subjects
  without per-subject hand-tuning. If you reuse the existing cast, keep
  **Sanaa** and **Lev** reserved as holdouts.
- **Inspect the real output visually.** Unit tests and fitting metrics cannot
  establish likeness, surface quality, clipping in motion, or clean engine
  imports. Judge outputs from unfamiliar angles, under moving light, in motion,
  and after reloading exported files.
- **Keep repeatable work scripted and replayable offline.** Cache approved
  inputs and generated observations immediately so replay never triggers
  unintended paid calls.
- **Protect baselines, provenance, and private data.** Keep secrets and private
  captures out of git. Do not delete or overwrite existing archived captures in
  `sources/` or prior baseline studies in `proof/`. Check
  [docs/provenance.md](docs/provenance.md) and
  [docs/provider-terms.md](docs/provider-terms.md) for existing licence and
  provider notes.
- **Be practical with paid APIs and GPUs.** Cache per-render outputs right away,
  batch active GPU experiments while a pod is warm, and shut rented pods down
  cleanly as soon as a GPU block ends.

## Running tests and gates

Start with the smallest check that exercises your change. Run from the
repository root. For scripts inside `scripts/`, run `.venv/bin/python -P` so
`scripts/profile.py` does not shadow Python's stdlib `profile`.

| Scope | Command |
| --- | --- |
| Viewer and JavaScript | `npm test` |
| Character Playground suite | `THRUM_OFFLINE=1 .venv/bin/python -m unittest tests/test_playground.py -v` |
| Focused Python example | `THRUM_OFFLINE=1 .venv/bin/python -m unittest tests/test_fitting.py` |
| Full Python unit suite | `THRUM_OFFLINE=1 .venv/bin/python -m unittest discover -s tests -p 'test_*.py'` |
| Sculpt empirical gate | `THRUM_OFFLINE=1 .venv/bin/python -m thrum_pipeline.verify.sculpt_fidelity.audit_cli --help` |

## Key references

- **Resume building and street assets** with [docs/asset-production.md](docs/asset-production.md). It records the two briefs, offline replay, Thrum engine proof, known fidelity gaps and next experiment. Use [thrum-building-build](.agents/skills/thrum-building-build/SKILL.md) for concept to package and [thrum-building-review](.agents/skills/thrum-building-review/SKILL.md) for independent inspection.
- **Resume Character Creation Playground** with [docs/handoff-playground.md](docs/handoff-playground.md) (`thrum_pipeline/playground/` & `web/playground.{html,css,js}`, launched via `.venv/bin/python -m thrum_pipeline.playground` on `http://127.0.0.1:5210`). Records the blank-slate prompt-first UX/IA decisions, pluggable providers (Nano Banana 3, MiniMax H3 via RunPod v2 + SSH tunnel, OpenAI ImageGen, Custom HTTP, offline Studio Simulator), RunPod spend/quota & `stopAt` safety leases, 10-point Wave 1→2 compiler, 3D handoff export (`workspace/sculpt-ready/<id>/`), holdout guards (`sanaa`/`lev`), and next live-test steps.
- [docs/handoff-mara-stage0.md](docs/handoff-mara-stage0.md) — **Active sculpt resume handoff:** Mara 10-view MakeHuman Stage 0 (`GNM v12` pure-quad Catmull-Clark on `MAIN`), current metrics, open items, exact resume commands, and ruled-out pitfalls.
- [docs/sculpt-architecture.md](docs/sculpt-architecture.md) — shared sculpting backbone, people fork, and exit gates.
- `proof/80-surface/` — Dec 18–20 connected surface solver (`pipeline/depth/shell/`), `recipe.json`, `HANDOFF.md`, and merge/patch forensics.
- `proof/83-body/` — full-body local defect studies (`CHIN.md`, `ARM-OVERLAP.md`, `HAND-OUTLINE.md`).
- `proof/98-sculpt/` — progressive Catmull-Clark multires, Blender `Multires` transfer, and fairing.
