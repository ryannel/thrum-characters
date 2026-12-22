---
name: thrum-merge-review
description: Review a Thrum reference set or surface when a contour, colour mask, seam, inferred detail or camera contribution is disputed in the private viewer. Skip routine offline replays, format validation and identity-only reviews.
---

# Review a Thrum merge

Decide whether the exported geometry matches the chosen capture. Check the same stage, person and camera the user is seeing, in the live viewer. Give a link that pins the stage. Preserve the earlier build. A successful export only proves the checks that ran.

## Reference sets in /references/

Read the [reference handoff](../../82-references/HANDOFF.md) for missing sources. Open the reported URL before changing anything. Confirm both hashes, the set decision if present and the selected angles. The turn starts with independent front and rear cameras. Link angles before comparing channels. **1∶1** shows the actual samples. Shift-drag changes one side. **Mark a spot** saves a source pixel. Keep the symptom and hypothesis separate and test the copied URL in a fresh session.

- Inspect coverage around the neckline and hips, then the back. **Coverage** measures warm pixels in fixed windows. **Coverage mask** shows which native body colours are eligible after excluding the head, opaque regions and uncertain boundaries. Check the original for pressure, support, changing bands or a new accessory even when the fields look continuous.
- Under **Why this recipe?** choose a chapter, then open the named comparison. [Orla’s two cuts](http://127.0.0.1:5204/references/?study=back) show an edited swimsuit on A and the V colour mask on B. On [Arun](http://127.0.0.1:5204/references/?study=men&person=arun) A is the original covered turn and B the later swim briefs request. Check Front, Rear and both sides. A higher skin pixel fraction on one image can coincide with less colour at the hips or a different silhouette.
- Distinguish an edit from a new draw. Use [Text only](http://127.0.0.1:5204/references/?study=fresh) to check dependence on earlier images. In [Mannequin](http://127.0.0.1:5204/references/?study=shell), inspect both **Hip 1∶1** and **Sternum 1∶1**. The triangles were requested. Compare nearby unrequested flecks separately. Treat painted motifs, inferred geometry and observed colour as distinct evidence.
- Check **Hip coverage** on the same fit and **Hip refit** on separate fits. An apparent gain can disappear under **Add hips** when two clear observations and a registration margin are required. Follow the strongest edge to both raw fields. Keep the failed [Arun instep](http://127.0.0.1:5204/references/?set=0cf13eea2a2bef4fe04bd49cb301f733436f5b4b92be24f8662677d219df893d&tab=part&u=Instep&v=Instep&l=colour&r=normal) outside the approved cast.
- Compare [flat colour and shaded pigment](http://127.0.0.1:5204/references/?study=pigment) in front and profile. Look for an opaque patch hiding the shading gradient. Read the channel before diagnosing a field problem. These two examples have colour only. A change in luminance cannot establish a normal direction or depth error.
- Open **Field support** for the approved export. Blue means the matching field is missing and pink means the first-hit normal faces away. Neither supplies depth or a normal to the export. Amber remains usable only with caution. A rejected edge can still be part of the silhouette.
- In **Cheek angles**, use the same oblique on both sides. A always shows the front patch. Change both channels to **Fine** or **Finest residual**. Compare **Resampling control** before attributing disagreement to the artist or generator. A mark on the derived patch can be traced to two native positions. Preserve the patch link and the approximate source pair separately.
- In **Body samples**, compare **Across cameras** with **Reduction control** at the same site. The trace returns to the two native centres. Misregistration or lighting can destroy correspondence even when average pigment agrees. A missing window stays unresolved.
- **Identity** uses a reflected opposite view on B, with marks recorded in the original coordinates. **Against guide** checks the same angle without reflection. **Closest other** deliberately loads a different named control. Check actual yaw, features and lighting before trusting the rank. Keep alternate characters out of the selected inputs.
- Use **Surface coverage** where available. Pink marks disagreement between eligible colour and blue. **Trace a conflict** centres both native samples. Check if a hand hides the hip, an angle has shifted or the garment itself changed. Area fractions depend on which triangles the rough fit retained.
- In **Choose views**, switch individual sources above the image. Rotate the inspection angle below it. A new source can reduce eligibility by exposing a conflict. Removing a contradictory image from this diagnostic cannot make its evidence safe for transfer.
- Under **Registration**, check the same region at zero and a small extra shift. The radius is relative to each view’s height. Narrow limbs can lose the entire safe interior. This bounds mask sensitivity with visibility fixed. It cannot verify camera calibration or the location of pigment.
- For a neckline or high hip, use **Opening test** on the front or rear coverage maps. Match the tip and camera set when comparing different cuts. Use **Separate tips** to compare depths on one set. Check the last third and the number of projected pixels there. The gap includes conflicting views and missing samples. Arm drift and an off-centre silhouette can move the test window.
- Compare both profiles and the lower turn of the chest. Projection uses an abdomen reference. Posture and camera changes can mimic lift. A normal edge exactly on a colour boundary may be a seam. Check the corresponding depth and the form in adjacent views.
- In **Colour edges**, compare the median turn to the pairs above and below it. A linked strip is a local extreme. Inspect the same pixels in the depth channel. The lower edge on Sanaa and the offset turn on Orla show why a smooth neckline alone cannot rule out a crease or compression.
- A decoded normal can differ from raw red or green. A normal derived from depth inherits its errors. Check the report before treating the two as corroboration. A close-up can add credible marks without repeating any of the original marks. Check the thumb and big toe sides, wrist orientation and foot length before using local maps.
- Open **Centring** on a poor oblique. Look at both angles. If a translation measured on the skull removes the blue strip on one side and orange strip on the other, inspect the camera first. Full mask search sees the entire target. Keep the nominal result for comparison.
- Use **Head maps** when one direction seems reversed. The base of a cropped neck is an artificial cut. Keep it out of silhouette sign checks. Verify the interior slope independently.
- **Reviewed cast** pins the seven approvals. **First attempts** preserves both test inputs before the decision. On Sanaa and Lev switch between **First attempt** and **Review decision** while keeping the observed pixel, channel and report hash. Check both after replay. Work on later phases starts with **Development**.
- Follow the matched rough links. Check the worst wrist as well as silhouette coverage. Distinguish an unused cell from a new sheet conditioned on the original, and both from a known control. A phase approval can permit broad shape and visible colour while excluding particular features. Preserve those limits.

## Rough subjects in /sculpt/

For an [ordered body trial](http://127.0.0.1:5204/references/?orbit=9ec9fdc9eb374dbb2a025585870d3aa9a6149abfdac9e0cd9ad30eb023228b85) compare the incoming view with its immediate parent. Then use **Inspect lock** on each earlier camera. A perfect lock includes unchanged misses. Inspect the final stage from an unseen angle to find gaps and floating fragments. Check the separate closed estimate against the same photographic inputs and read the number of lost front hits before preferring it. For different camera orders use a comparison on the common unused photographs. See [the review and replay](../../83-body/ORBIT.md#the-camera-study-in-one-replay).

Use the saved link and the two linked records. Verify the GLB keys, source, fit or withheld flag, camera set and displayed units. Keep the old URL. If a record or checksum is missing, name it and keep inspection open. For an older head link use the head procedure below.

Check colour, mask, calibrated depth and normals on the same rays. For a mask-only comparison leave depth and normal agreement unknown. Turn the clay slightly and check the neighbouring registered camera. Free rotation leaves the evidence and measurements fixed. Mark the spot at the view you want to share. Put the visible symptom and possible cause in separate fields. Copy the link, then reopen it in a fresh session.

- If two silhouettes nearly coincide, look for additional surfaces behind the first hit. A side view can expose a duplicated limb. Foreground-only depth agreement can miss an entirely filled opening.
- Use **Outline errors** to separate a missing patch in blue from excess shape in orange. It restores the registered camera. Check the neighbouring angle and the actual clay before calling a blue patch a hole. A view-dependent mismatch can also reflect camera error.
- Toggle **Support**. Pink identifies supplied shape. Teal only means multiple cameras gave nearby depths. A thin part may be plausible from the front at several thicknesses. Inspect its attachment from behind.
- To isolate a camera change, compare **Before alignment** to **Strict outlines** on the same aligned cameras. To isolate the normal term, compare **Depth only** to **Depth + normals** from the same seed. A failed common-ray test depends on masks and camera assumptions. It cannot identify which one is wrong.

Return the matched comparison and the clearest regression. State which data were actually withheld. Stop here for rough subjects.

## Verify head evidence

Read the selected step's `key`, `sheet` and `used` in the viewer record. For `/work/` use `.cache/surface80/sheets/<person>/<seed>-clean/live/work-steps.json`. The optional **Refined** step in `refined.json` must name the last ten-camera export as `parentKey`. The viewer gives it position 11 for navigation. The raw stamp experiment has a separate `steps.json`. Use the export key to distinguish builds that share a stage number. Exclude `previous`. The current page heading can refer to a later step. Check that the selected camera entered the fit. An unmerged reference is a prediction test.

Check the same pixels on both sides. Use the camera buttons to return to the registered view after rotating the clay. Compare the whole silhouette and features in **Photo** and **Clay**, paired **Depth**, then paired **Normals**. When the raw experiment offers both normal sources, switch from **From map** to **From triangles**. The joined sculpt already uses the mesh. Map colours can continue cleanly across an impossible fold. Turn a little on either side of the camera to see which ridges are physical and which are shading. Inspect small problem areas at equal zoom. State which comparisons you actually saw.

## Measure what you see

Use **Inspect differences** and the selected step's `inspections[view]` for measurements at native resolution. Quote the mesh key, missed and outside pixels, depth and both normal errors with units. `normal` measures supplied directions. `surface` measures geometry. Depth is relative, in model millimetres. Keep signed depth and tail errors separate from coverage. A ray can hit the far wall of an open shell and still count as covered. Check for an inverted normal or a large negative depth across a connected region. An oblique can show two edges while the front is unchanged.

Check **Extra ridges** and **Flattened edges** together. They compare changes of surface direction between neighbours at a fixed physical distance. A displaced edge can produce both signals. Follow that edge to its ends and inspect the same surface from both adjoining angles. Review the opposite side too. When comparing builds keep the camera and crop fixed. The first ranked area can move. Count lost neighbours and check the matching depth jump before crediting a lower bend score.

Check **Coverage gaps** or **Open seams** for gaps between pixel centres, **Join lines** for sharp source changes, **Competing surfaces** for repeated switches and **Mesh creases** for folds within one input. Inspect the largest clusters and any visible problems the ranking missed. A detector can also mark a real fold in the reference. Give the supporting crop or location and separate observations from suspected causes.

## Decide whether to advance

For a closed body, compare [the camera trials](http://127.0.0.1:5204/references/?orbit=5023ec80162c16d1d502b417185ce989f3331eda7f604ca1d2f92fea7dc69254&window=feet) on the same unused photos. Audit the exported geometry with `THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_intersections.py BUILD`. Check the counts of crossing pairs, affected triangles and visible reverse faces. A closed mesh can still intersect itself. The test excludes coplanar contact and shared edges.

Check the toes from below with the same lens on both sides. A higher outline score can hide a flat undersurface. Keep raw depth separate from the score after aligning to the shin. Verify the reloaded mesh against all protected camera rays after editing hidden regions.

Call a view unresolved if there is an unexplained extra contour, open join, lost relief or wrong outline. One bad angle blocks a clean result even when other views improve. Preserve the raw step and record the smallest failing comparison. Repeat on a contrasting head and at the preceding step before attributing a flaw to a specific merge. The same script must work without named anatomy fixes, individual thresholds or a warped reference.

For a new candidate check the earlier cameras again with unchanged calibration. A locked step promises unchanged earlier hits. A joined surface can move them, so report both gains and losses. Check the original sheet for pose or expression changes where the maps disagree. On a low view, a closed eyelid does not describe the open eye in the front. Keep the whole capture in the comparison and identify which data the fit withheld. Leave likeness, unresolved gaps and the limits of the evidence explicit.

