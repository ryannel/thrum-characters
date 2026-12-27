---
name: thrum-building-build
description: Turn an approved architectural concept or local reference set into an editable Thrum shop house, exterior or walkable level. Use for building briefs, Nano Banana reference planning, offline fitting, assembly and packaging.
---

# Build a Thrum shop house

Read [vision](../../../vision.md) and [the runbook and current handoff](../../../docs/asset-production.md). Run from the repository root. Start by inspecting the job's `asset.json`, `refs` and `fit` if present. Work in a fresh directory under `workspace/` for any new design. Keep reference images and generated packages private.

1. Choose what the player can do. For a passing street use `examples/assets/loom.json`. For entry, stairs and furnished rooms use `examples/assets/reed.json`. Copy the brief with a new ID. Record the known frontage, bay count, storeys, trade, sign and palette. Describe the few features that make this address distinctive. Preserve unknowns as assumptions. The current recipe supports attached three or four storey shops.
2. Run `.venv/bin/python thrum.py asset plan BRIEF JOB`. Inspect the views, dependencies and missing count. Import approved images with `capture BRIEF JOB --local DIR`, using `--only concept` for a single source. Only with authorization for uploads and cost, explicitly enable `THRUM_OFFLINE=0` and `capture --online --limit N`. Check the concept before commissioning dependent views. Hold `reverse` aside for review. Avoid spending on extra views until you can name a defect they resolve.
3. Return to `THRUM_OFFLINE=1`. Run `asset fit BRIEF JOB`. Compare the measured and proposed boxes in `fit/openings.png`. Inspect missing observations, scale changes and per-frame displacement. Store justified corrections in a separate file tied to the front image hash. Keep the uncorrected result for comparison.
4. Run `asset build BRIEF JOB --viewer` with any materials, depth, corrections and SDK flags from the runbook. Follow `asset.json` to the immutable build. Keep adjustments in data or a reusable recipe. Preserve edited masters in a new revision.
5. Apply [thrum-building-review](../thrum-building-review/SKILL.md) before sharing. Deliver the package, walk or viewer, references to evidence, and a short list of design discrepancies. Report observed geometry, scripted assumptions and current rights separately. Keep the stage at candidate until the appropriate design, visual and rights reviews are recorded.
