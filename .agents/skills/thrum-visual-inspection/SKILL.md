---
name: thrum-visual-inspection
description: Visually inspect Thrum sculpts, reference maps, and Sculpt Inspector renders using zoomed regions and empirical hotspot sheets. Use before reporting a sculpt, reference map, or viewer build as ready, or when diagnosing a visual defect. Not for motion or rigging sweeps (thrum-motion-inspection) or hair grooms (thrum-hair-review).
---

# Thrum visual inspection

Full-frame overviews and global medians hide local failures: a body with a `3°` median normal error can still have a throat scar, an armpit fold, blobby fingers, or a crater on the back deltoid. Pair every overview with zoomed pixel checks driven by empirical diagnostics, and verify the live viewer matches offline renders.

## What done looks like

An inspection is complete when you have:

1. Run [audit_cli.py](../../../thrum_pipeline/verify/sculpt_fidelity/audit_cli.py) on the exported GLB and read its JSON output alongside both generated sheets (`audit_regions_zoom.png` and `audit_hotspots.png`) at high resolution.
2. Checked the same build in `/sculpt.html` using a deep link pinned to the exact character, subject, stage, view, and mode, confirming the live mesh and normals match the offline export.
3. Reported the main finding first, separating **verified observations** (seen directly in zoomed pixels or measured output, naming the region, angle, channel, and file path) from **suspected causes**, and stating clearly whether each defect is fixed or still open.

Passing global medians or Front-only checks never waive a visible local defect.

## What to look for (traps that fool a quick glance)

- **Map normals vs. triangle geometry:** Interpolated map normals can look smooth across an impossible fold. Check plain clay and flat-triangle abrupt turns, and rotate slightly off the registered camera so physical ridges separate from shading.
- **Input maps before the solver:** Inspect native reference `Normals`, `Depth`, and `Mask` at 1:1 before blaming geometry. Watch for tile seams across the torso or pelvis, privacy-cover borders imprinted as creases in normals, studio backdrop pockets webbed between fingers, and flat balloon depth maps.
- **Behind the first hit and off-axis views:** Two coinciding silhouettes can hide a duplicated limb or a flat back wall; side-profile arm overlap can carve craters into back deltoids and flanks. Always inspect unfamiliar obliques, profiles, and rear views—not just the fitting cameras.
- **Viewer parity:** Confirm `/sculpt.html` is serving the native-resolution stage mesh with per-stage vertex normals rather than a coarse proxy or stale base-stage normals, and that Reference and Sculpt panes stay 1:1 framed.
- **Contact sheets:** Label every column on every row so crops cannot be misread out of context.

For deeper multi-view merge diagnostics (field support, resampling controls, and depth-layer conflicts), see [proof/80-surface/thrum-merge-review/SKILL.md](../../../proof/80-surface/thrum-merge-review/SKILL.md).
