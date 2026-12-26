---
name: thrum-visual-inspection
description: Inspect Thrum sculpts, reference maps, and viewer renders by pairing full-frame overviews with zoomed-in checks of hotspots and defect-prone regions. Use when reviewing a new or rebuilt sculpt, checking normal or depth maps, auditing Sculpt Inspector output, or verifying a solver or viewer fix before showing it to the user. Not for motion/rigging sweeps (thrum-motion-inspection) or hair grooms (thrum-hair-review).
---

# Thrum visual inspection

Full-frame overviews and global averages hide local failures. A body with a `3.0°` median normal error and `0.97` silhouette IoU can still have a knife-slash mesh tear on the breast, a horizontal tile seam across the pelvis, a blurry depth map, or twisted hands. Pair every overview check with zoomed-in inspections of the areas most likely to fail, and fix or call out what the close-ups reveal before handing the build to the user.

## Pick areas of interest from the actual build

Do not rely on a generic glance alone. Derive your zoom targets from four concrete signals on the current build:

1. **Error hotspots on the sculpt.** Open the live On-Sculpt Error Map (`Errors` mode in `/sculpt.html`, or panel 4 of the diagnostic plate) and inspect every red, orange, or magenta cluster zoomed in:
   - Sharp vertical or diagonal red slash lines usually mean a mesh foldover or hard backtracking snap (`damp_foldovers`), not missing detail.
   - Bright magenta ribbons along an outer limb or finger mean silhouette spill from Stage A pose offset or under-converged contour pull.
   - Broad red patches across a locked primary view mean conflicting input views, a pose mismatch (such as twisted wrists or ankle pitch), or a solver weight shutting off on steep creases.
2. **Input maps at native zoom before blaming the solver.** Zoom into `Normals` and `Depth` in the Reference pane or native files:
   - Check tile boundaries across the torso and pelvis for straight horizontal or vertical lines (a zero-overlap tile seam in normal prediction).
   - Check privacy-cover edges (cobalt-blue pigment borders) for baked garment creases or flat triangles in the normal map.
   - Check fine landmarks (face, clavicles, bust, navel, knees) in `Depth`. A smooth silhouette balloon with flat interior features means depth failed even when overall contrast looks high; confirm `audit_reference_depth` slope consistency and `audit_reference_normals` tile-seam checks pass.
3. **Viewer parity against offline clay renders.** Compare the live browser view in `/sculpt.html` side by side with the Blender clay render at matched framing. Confirm the viewer is serving the native high-resolution (`L2`) mesh with true per-step vertex normals rather than a coarse `L1` proxy or stale base-stage normals, and that the Reference and 3D panes frame the subject at the same scale.
4. **High-risk junctions and later angles.** At full-body scale, always zoom into the regions that break first — **face (eyes, nose, lips, ears)**, **armpits and lateral torso**, **under-bust crease**, **pelvis and hips**, **wrists and hands**, and **knees** — and step through every locked build stage (`0 → N`) across **Front**, **West/East**, and **Back** so cross-angle drift or over-locking jumps out immediately.

## What done looks like

A visual inspection is complete only when:

- You have inspected both the full-frame overview and zoomed-in views of every hotspot and high-risk region you identified, using the actual rendered pixels (via `read_file` on zoomed crops/plates or synced close-ups in `/sculpt.html`).
- Passing global metrics are never used to wave away a visible local defect (inverted-triangle tear, tile seam, cover-edge imprint, blurry depth map, viewer/Blender mismatch, or unresolved red error cluster).
- Your report leads with the main finding, separates **verified observations** (seen directly in zoomed pixels or measured output, with region, angle, channel, and file path) from **suspected causes**, and states clearly whether each defect is fixed or still open.
