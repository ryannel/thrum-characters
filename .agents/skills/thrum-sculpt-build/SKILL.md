---
name: thrum-sculpt-build
description: Builds, tunes, and debugs static 3D character sculpts from calibrated multi-view references. Use when reconstructing a head or full-body mesh, adding views to a locked sculpt, or diagnosing surface scars, folds, softness, or multi-view conflicts. Not for motion or rigging sweeps (thrum-motion-inspection), hair grooms (thrum-hair-review), or expression capture review (thrum-face-review).
---

# Thrum sculpt build

Build a clean, watertight bare-clay sculpt that honors the calibrated reference views before moving on to materials or rigging.

## What done looks like

A sculpt stage is ready only when `audit_cli.py` exits `0` on every audited view, you have inspected the generated zoomed plates (`audit_regions_zoom.png` and `audit_hotspots.png`) and the live `/sculpt.html` view, and previously locked views show no regression.

```sh
THRUM_OFFLINE=1 .venv/bin/python -m thrum_pipeline.verify.sculpt_fidelity.audit_cli \
  --mesh PATH/TO/sculpt.glb \
  --cameras PATH/TO/solved_cameras.json \
  --views-dir PATH/TO/views \
  --maps-dir PATH/TO/maps \
  --views front \
  --out-dir PATH/TO/audit_out
```

Add `--locked-mesh PREV.glb --locked-views front` whenever adding a new view on top of locked views, and `--trace-dir PATH/TO/substeps/` to attribute failing patches across intermediate solver meshes (`audit_substep_trace.png`).

When the gate fails, investigate the failing regions, trace which sub-step introduced each defect, fix the underlying cause, and re-run until it passes. Do not present a build as ready while the gate is red; if you are genuinely blocked, report the failing checks, the zoomed crop, and the sub-step trace.

## Prior art worth reading before inventing

This repository already solved several hard reconstruction problems. Check the matching study before designing a new workaround:

- [Sculpt architecture](../../../docs/sculpt-architecture.md) — shared backbone, people specialist fork, and exit gates.
- [Dec 18–20 connected surface solver](../../../proof/80-surface/HANDOFF.md) and [recipe](../../../proof/80-surface/recipe.json) — `pipeline/depth/shell/` (`solid.remesh`, `occluding.fit`, `screen.fit`, `strain_fit.recover`, `anchors.bind`, `safety.safe`). See [Lev's ridge study](../../../proof/80-surface/holdout/ridge.md) for how depth-layer contour matching and sub-step patch tracing resolved false creases.
- Full-body local defect studies in `proof/83-body/`: under-chin depth jumps ([CHIN.md](../../../proof/83-body/CHIN.md)), arm-over-torso overlap ([ARM-OVERLAP.md](../../../proof/83-body/ARM-OVERLAP.md)), and hand/finger contours ([HAND-OUTLINE.md](../../../proof/83-body/HAND-OUTLINE.md)).
- [Full-body multires and fairing](../../../proof/98-sculpt/README.md) — progressive Catmull-Clark displacement, Blender `Multires` transfer, and fairing controls.

## Non-obvious facts and ruled-out approaches

- **Head-to-body scale conversion:** Parameters in `proof/80-surface/recipe.json` were tuned for heads (`span ≈ 0.24 m`). On a full body (`span ≈ 0.85 m`), scale physical thresholds down by ~3.5× (for example, `occluding.fit(..., jump=0.014)` and `layers={"radius": 0.014, "spread": 0.028}` for ~1.2 cm overhang jumps) and keep face and hand mesh spacing at or below `1.0–1.35 mm`. Uniform `~3 mm` body meshes cannot resolve eyelids, lips, or fingers.
- **Self-contacts in starting bases:** Parametric rigs such as GNM often contain pre-existing self-contacting triangles (inner mouth bag, armpits, elbows) that cause `safety.safe()` to raise immediately. Clear them first (for example with `solid.remesh(..., clearance=1, genus=0)`).
- **Approaches already ruled out on forward-arm full bodies:** Unwelded multi-view `Sequence` sheets (stepped overlap seams and double-limb ghosts), two-layer `paired.close()` extrusion (thick slab forearms and hands), visual-hull carving (`hull.py`, carves phantom fins from forward arms), and `fit.refine` diagonal steps on coarse meshes (shreds fingers and adds facial noise).
- **Local environment quirks:** Run scripts under `scripts/` with `.venv/bin/python -P` so `scripts/profile.py` does not shadow Python's stdlib `profile`. Set `THRUM_OFFLINE=1` for offline replays and tests.
- **Viewer publication:** Keep the leading build promoted to `MAIN` in `web/public/sculpt-inspector/index.json` (not hidden under Experiments), and share direct deep links (`?character=...&subject=...&stage=...&view=...&mode=...`) when handing off a build for review.
