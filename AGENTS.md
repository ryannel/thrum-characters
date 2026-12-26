# Working in Thrum

Read [vision.md](vision.md) first. It is the authoritative guide for what we are
building, our quality and motion bars, the asset-versus-engine physics boundary,
our licensing and provenance rules, and how we prove capabilities.

Apply the `prompting-agents` skill before you hand a prompt to another agent.
Apply the `thrum-visual-inspection` skill before reporting any sculpt, reference
map, or viewer build as ready.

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

## Running tests

Start with the smallest check that exercises your change. Run from the
repository root.

| Scope | Command |
| --- | --- |
| Viewer and JavaScript | `npm test` |
| Focused Python example | `THRUM_OFFLINE=1 .venv/bin/python -m unittest tests/test_fitting.py` |
| Full Python unit suite | `THRUM_OFFLINE=1 .venv/bin/python -m unittest discover -s tests -p 'test_*.py'` |
