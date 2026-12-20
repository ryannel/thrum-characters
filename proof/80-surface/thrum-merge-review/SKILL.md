---
name: thrum-merge-review
description: Reviews a Thrum head sculpt against its source in the private viewer. Use when judging a new camera or merge, checking seams or duplicated contours, deciding whether a view is ready, or testing the same solver on different people.
---

# Review a Thrum merge

Decide whether the exported geometry matches the chosen capture. Check the same stage, person and camera the user is seeing, in the live viewer. Give a link that pins the stage. Preserve the earlier build. A successful export only proves the checks that ran.

## Verify the evidence

Read the selected step's `key`, `sheet` and `used` in the viewer record. For `/work/` use `.cache/surface80/sheets/<person>/<seed>-clean/live/work-steps.json`. The optional **Refined** step in `refined.json` must name the last ten-camera export as `parentKey`. The viewer gives it position 11 for navigation. The raw stamp experiment has a separate `steps.json`. Use the export key to distinguish builds that share a stage number. Exclude `previous`. The current page heading can refer to a later step. Check that the selected camera entered the fit. An unmerged reference is a prediction test.

Check the same pixels on both sides. Use the camera buttons to return to the registered view after rotating the clay. Compare the whole silhouette and features in **Photo** and **Clay**, paired **Depth**, then paired **Normals**. When the raw experiment offers both normal sources, switch from **From map** to **From triangles**. The joined sculpt already uses the mesh. Map colours can continue cleanly across an impossible fold. Turn a little on either side of the camera to see which ridges are physical and which are shading. Inspect small problem areas at equal zoom. State which comparisons you actually saw.

## Measure what you see

Use **Inspect differences** and the selected step's `inspections[view]` for measurements at native resolution. Quote the mesh key, missed and outside pixels, depth and both normal errors with units. `normal` measures supplied directions. `surface` measures geometry. Depth is relative, in model millimetres. Keep signed depth and tail errors separate from coverage. A ray can hit the far wall of an open shell and still count as covered. Check for an inverted normal or a large negative depth across a connected region. An oblique can show two edges while the front is unchanged.

Check **Extra ridges** and **Flattened edges** together. They compare changes of surface direction between neighbours at a fixed physical distance. A displaced edge can produce both signals. Follow that edge to its ends and inspect the same surface from both adjoining angles. Review the opposite side too. When comparing builds keep the camera and crop fixed. The first ranked area can move. Count lost neighbours and check the matching depth jump before crediting a lower bend score.

Check **Coverage gaps** or **Open seams** for gaps between pixel centres, **Join lines** for sharp source changes, **Competing surfaces** for repeated switches and **Mesh creases** for folds within one input. Inspect the largest clusters and any visible problems the ranking missed. A detector can also mark a real fold in the reference. Give the supporting crop or location and separate observations from suspected causes.

## Decide whether to advance

Call a view unresolved if there is an unexplained extra contour, open join, lost relief or wrong outline. One bad angle blocks a clean result even when other views improve. Preserve the raw step and record the smallest failing comparison. Repeat on a contrasting head and at the preceding step before attributing a flaw to a specific merge. The same script must work without named anatomy fixes, individual thresholds or a warped reference.

For a new candidate check the earlier cameras again with unchanged calibration. A locked step promises unchanged earlier hits. A joined surface can move them, so report both gains and losses. Check the original sheet for pose or expression changes where the maps disagree. On a low view, a closed eyelid does not describe the open eye in the front. Keep the whole capture in the comparison and identify which data the fit withheld. Leave likeness, unresolved gaps and the limits of the evidence explicit.

