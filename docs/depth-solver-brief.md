# Build a depth-driven character solver for Thrum

> Historical brief. Its credit allowance applied to the original experiment. See the [roadmap](roadmap.md) for current priorities. Paths to local study files require the original workspace.

Improve both the Nano Banana capture prompts and the shared solver. Given one portrait and a standard recipe, generate a ten-view turnaround, registered depth and normal maps, and a riggable MakeHuman sculpt that preserves likeness in plain clay. Use the same process for Orla and Arun. A third person should need no code changes.

## Start with the failure we can measure

In Orla’s comparison (local `proof/77-nasal/orla/diagnostic.jpg`), the whole nose looks enlarged, from the bridge to the tip and wings. A preliminary cross-section puts the bridge at 19.4 mm in the original front depth, 18.2 mm in the turnaround front, 23.2 mm after initial landmark fitting and 23.0 mm on the fitted cage. With depth disabled the same cage measurement was 22.4 mm. These are model-scale estimates. The section was taken 19 mm below the pupil line at a 62.5 mm pupil span, measuring width at half the relief above a chord spanning ±21 mm.

Reproduce or challenge that finding. Trace where reliable depth information is lost from the source pixels through camera fitting, surface fitting, smoothing and export. Explain why the current objective accepts the result. Fix the earliest shared cause you can demonstrate. Avoid nose-specific scaling, character branches, hand edits and thresholds tuned to these two faces.

## What the sculpt must reproduce

Treat front, back, left and right as four independent acceptance tests. Aim for agreement at every reliable visible pixel. Render depth from the actual exported surface through each recovered camera and compare it with its source. A good overall score must never hide a bad view or a locally flattened feature. Test both the broad shape and fine relief, including the bridge, tip, nostrils, eyelids, lips, ears, jaw and crown.

On a clean control, render consistent maps from a known mesh the solver can represent. Start from a different shape. Require 100% of valid interior pixels in each main view to agree within measured rasterisation and sampling precision. Separately test inaccurate camera labels, depth scales and conflicting maps. This tells us how much error comes from the solver itself.

Nano Banana gives us estimated relative depth. Set tight numerical tolerances for real captures from measured repeatability and cross-view agreement. Freeze them before the final evaluation. Show the median, 95th percentile, fraction within tolerance, coherent patches of error and coverage for each view. Make camera and depth calibration auditable and keep the comparison fixed across candidates. Account for excluded pixels. A difficult region cannot pass by losing coverage or by locally warping the reference to match the answer.

Use the four obliques and the views from above and below to fill gaps and check the main views. Show where the extra views help or hurt. Report conflicting evidence and distinguish observed surfaces from inferred ones.

## Improve the capture prompts and prove they work

Use only the chosen portrait to condition the turnaround. Earlier swaps risked copying the clay guide’s head shape. Keep clay guides out of capture. Leave Tripo and hair generation out of this study.

Aim for eight level views around the head at 45° intervals, one camera high over the crown looking down and one beneath the jaw looking up. Move the camera around a still subject. Keep the same identity, expression, head-to-neck pose and scale. Describe what should be visible in each difficult view. The crown should show the scalp from forehead to occiput. The underside should expose the surface from chin tip to throat between both sides of the jaw. A bowed head or a close-up of the nostrils can still miss the target.

Compare the earlier prompt (local `proof/75-photo-fit/prompt.txt`) with the [unlit template](../templates/head-unlit.txt) and test improvements on both people. Study 76 already estimated about 74–75° above and 59–62° below on selected colour sheets. Those estimates alone say little about usable depth. Score actual pose, newly visible surface area, sampling detail and remaining blind spots under the jaw and on the crown. Check the other eight views for duplicates, missing angles and identity drift. Keep flat, shadow-free pigment and fine skin detail through the turn.

Improve the depth and normal prompts too. Review the colour sheet before requesting maps. Require depth and normals to preserve its exact framing, outlines and feature positions. Measure registration inside each head as well as around the rim. Wire verified prompt improvements into the ordinary capture path. Save the exact prompts, source hashes and per-attempt outcomes, including failures. Show whether the new captures actually improve the sculpt with the solver held fixed.

Reuse Orla’s saved inputs (local `proof/75-photo-fit/orla/source.json`) and Arun’s saved inputs (local `proof/75-photo-fit/arun/source.json`) first. See the capture (local `proof/75-photo-fit/portrait.py`), input preparation (local `proof/75-photo-fit/inputs.py`), angle experiments (local `proof/76-coverage/`) and [solver](../pipeline/clay/fit.py). Arun’s saved geometry sheet failed colour review. Preserve that restriction. Use new captures only to answer a specific unresolved question, within the remaining portion of the existing 500-credit Nano Banana allowance. Keep billing unchanged.

## Make the solver reusable for full bodies

Design the camera, depth fusion, visibility and evaluation code to work at different scales and with different anatomy. Keep head landmarks and rig constraints separate. Prove this with a small known-geometry full-body test using the same core, including limb occlusion and an area seen only from an oblique angle. Preserve a path for high-resolution head observations on the same body. See the [whole-character design](full-character.md). A finished full-body character is outside this pass.

## Evidence and stopping point

Preserve the current baseline. Add regression tests for the original failure, a correct shape that should remain unchanged and inconsistent maps. Reserve independent views or cases from tuning. Compare the current solver, depth disabled, four main views and all ten on matched evidence. Show how much each fit depends on the depth values by changing a known local feature in a controlled input and measuring its recovery. Check that improvements survive export and that the rig still works. Follow [the project’s test budget](../AGENTS.md) and keep publication checks intact.

Save a new study under `proof/` with matched reference and clay views, depth renders, signed error maps, close-ups, per-character results, regressions, commands and actual check outputs. Include the command for a new portrait. Keep the last validated builds available in the private viewer and label experimental candidates separately. If a target remains unmet, show the smallest reproducible failure and what limits it. Finish the independent offline work even if capture is blocked.
