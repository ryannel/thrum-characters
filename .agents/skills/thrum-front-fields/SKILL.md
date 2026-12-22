---
name: thrum-front-fields
description: Diagnose depth, normals or a first hollow sculpt in Thrum. Use to decide whether the original photograph, model settings, camera alignment or geometry is losing detail, and whether to use full-frame or same-photo window predictions.
---

# Review a single front

Keep the approved, covered exposure fixed. Confirm its digest, native dimensions and orientation. Start from the [front evidence and replay](../../../proof/83-body/FRONT.md) and [handoff](../../../proof/83-body/HANDOFF.md). Pin the test fields and camera before trying another measurement. Leave other views and holdouts out of a front-only fit.

## Compare alternatives

For a [Studio front](../../../proof/83-body/REVISED-FRONT.md#studio-replay), compare one and four offsets at the same camera. Check the original depth and normal scores and the withheld regions separately. Reopen **Save set → Build first hollow** from the kept Detail capture after collecting all arrays. A restored photo or a matching silhouette alone cannot validate a surface. Measure new landmarks on each new take. Keep the archived colour probes specific to their original photo.

For [the revised first hollow](../../../proof/83-body/REVISED-FRONT.md), start at **Orla · Front study → Compare → Quality**. Check **Compare forehead** and **Compare eyelid**. The first pair tests colour bias, the second tests loss of a visible fold. Select spots from colour alone before loading the mesh. Keep a dense whole-frame prediction as a second check on fine local directions. Reserve wider windows until after export. Check depth against the original and the four-offset estimate separately. A bound on incident pixel edges applies only to the original grid.

Consult [the 47.58 MP controlled comparison](../../../proof/83-body/HIGH-RESOLUTION.md#one-fixed-photo) before buying another prediction. Compare common support and native triangles. Check whether seams move when window starts move, whether the additive prior lost precision and which observations the model actually saw. Preserve the unmodified return. A full-size output can start from a much smaller input. The best current full-frame control combines four registered Sapiens2 5B depth offsets and one normal. Verify detail against a wider reserved crop and report raw and rotated scores. A same-model check favours its own camera.

Use [the direct front protocol](../../../proof/83-body/COVERS.md) for a new covered exposure. Inspect the mask against the full-colour source before trusting overlap. A white sclera passed as background in the first hollow despite exact agreement with that mask. Require measured coarse support, eye localisation and full enclosure. Keep finger and limb gaps open. Compare projected triangle directions from the reloaded GLB against the original observations, even after changing the fields used for fitting.


Use [Orla · Front study](../../../proof/83-body/FRONT.md#compare-the-five-front-trials) for a short view of the same photograph through five exports. Start with **First hollow** on the left. At **Quality → Wider crop**, choose a region, compare raw and aligned percentages, and select the trial to inspect its visible normals. Verify the copied link after changing hands. Never select by the aligned score alone. A ranking that changes under a single tilt leaves the absolute direction unresolved.


## Find the first place the detail disappears

1. Open **References → Photo** at **1∶1**. Confirm **Original** below the image. Pick two close features, e.g. the upper lid fold and lid edge. Mark the source pixel and reopen **Copy link**. Record the spacing in source pixels and in samples at the model input. Verify the finger and thigh gaps at that size.
2. On the same region compare the independently predicted **Normals** with **Slopes** derived from the native depth. Check axes before decoding. The viewer maps red to left. The solver uses right, up, toward the eye. Vector length, the sign across a known bend and the direction at the blue boundary matter more than how attractive the preview looks.
3. Inspect **Sculpt → Clay**, rotate slightly, then compare **Errors** at 1 mm and 5°. Check the reloaded GLB against the fixed original on every valid ray. Look at silhouette misses, ridges, undercuts, fingertips, overlaps, unsupported rims and connected components. Use the [incoming-view check](../../../proof/83-body/ORBIT.md#reproduce-the-decision) before moving on. Exact reproduction of fitted heights can coexist with wrong measured directions.

## Challenge the inference path

A joint RGB map sheet can agree on the silhouette and fail on surface direction. Split panels exactly, check decoded unit lengths before normalizing, then compare centred and adjacent-triangle slopes on native and common grids. Check visible markings against adjacent strips. See the [one-call Nano control and replay](../../../proof/83-body/NANO-PAIR.md).

At a large depth residual along an overlap, [test the sensor grid](../../../proof/83-body/FRONT.md#how-much-error-comes-from-sampling-an-edge). Sample the reloaded GLB through the lower-resolution camera and apply the original registration. Compare this with the direct triangles. Vary subpixel coverage, count missing rays separately, and check signed coincidences with the real residuals. Use this to locate ambiguity. Keep the original acceptance score.

For a [visible overlap](../../../proof/83-body/FRONT.md#where-do-two-visible-surfaces-meet), trace the position in colour, depth and normals independently. The darkest shadow can miss the edge. Compare a continuous local solve with a cut using the same measurements, and check both against a separate crop. Keep the entire registered domain. Record order at each pair, exact native silhouette, open edges and intersections after export. An edge that looks correct from the front can leave a gap when rotated. No measured underside exists there.

At a known painted boundary, run the [signed step check](../../../proof/83-body/FRONT.md#flag-a-false-step-before-trusting-the-range). Compare the measured change in depth with the sum of the individual slopes. Check the direction of the residual across the entire boundary and on each visible side. If the warning fires, withhold the patch from locks and inspect both estimates. The demonstrated repair uses a synthetic marker with no physical relief. A true overlap requires a different test.

Before paying for more source pixels, repeat a known prediction at the same precision and check its actual values. Then vary only the input sample density and hold the box, spacing at the model and framing fixed. For a tighter crop, compare both candidates on its common inner area. [Orla’s controls](../../../proof/83-body/FRONT.md#do-more-source-pixels-fix-a-smooth-face) separate the gain from framing from the gain in native detail. A nearly unchanged median can hide a clearer lid edge.

Test colour sensitivity on an unmarked patch with known zero change of shape. Compare the signed central response with an adjacent ring and a distant check. On the existing covered regions, measure across each boundary and compare with flanking chords. Check both the raw predictions and the exported surface. [A soft boundary](../../../proof/83-body/FRONT.md#can-colour-move-the-surface) can leave a weaker range response but a stronger turn in the predicted normal. Preserve the original pixels and exclude unreliable measurements from later locks.

Work from raw floating-point outputs. Preserve the PNGs for inspection only. Record checkpoint revision, hash, input resize and padding on each side, dtype, device, model grid and any activation or axis change. Check the same normalized tensor in two implementations. Use a flip and undo it in space and in normal X. A prediction from a reflected image is a consistency check.

- For [Sapiens2](https://github.com/facebookresearch/sapiens2) baseline the task heads at 1,024 × 768. A 4K backbone alone provides neither a normal head nor a pointmap head. Keep canonical XYZ and the predicted scalar separately. The official pointmap demo smooths values during export. Check raw neighbouring camera X coordinates for reversed order, and check mixed differences for the diagonal four-pixel oscillation.
- For the diagnostic, shift the normalized input by 0, 1, 2 and 3 integer columns. Undo each by slicing its prediction. Preserve all supported rays. Exclude newly padded margins in full-bleed windows. Compare 0 alone, 0 + 2 and all four. Keep full precision from decoder through integration. A half-precision XYZ file widened on load still has very few distinct depth levels.
- Measure all four one-pixel triangle orientations before trusting a depth. An alternating depth error cancels in a centred difference. Check reversed X edges, the mixed difference of each 2 × 2 block, mirrors and the actual exported faces as well. See the [phase controls](../../../proof/83-body/h3_phase_audit.py). Averaging only repeated estimates of the same ray leaves spatial sampling intact. Separate the benefit from any change in the global range calibration.
- When the predictor, original stamp and fit have different grids, replay the original heights and support weights first. Compare direct conversion with conversion through the stamp. Verify each grid’s camera snap, count missing rays and rescore both reloaded exports. The [Orla grid check](../../../proof/83-body/REVISED-FRONT.md#which-changes-come-from-resizing) shows why a cleaner depth comparison alone cannot qualify a sculpt.
- If the full frame loses detail, first cut overlapping windows from that exact exposure. Record the pixel rectangle and pixel-centre convention. Check changes of depth scale, offset, normal tilt and projected feature position on separate held-out blocks. Report the unaligned errors as well. A window that needs a large warp or moves a landmark is unreliable. Never silently treat a redrawn close-up as a registered patch.

Use **References** in a front comparison. Pick a model below the left pane and use the bottom strip for the right. **Same model** follows the strip. Each **1∶1** uses the map on that side. Use **Focus** to change the registered region. Inspect the same spot in a crop and a wider crop before trusting local detail. Depth and even the apparent tilt can change with framing. Preserve the full-image range as an anchor. Report each held check separately from the original score.

Use the [RunPod procedure](../thrum-runpod/SKILL.md) for authorised new measurements. For replay, stay offline. Keep the unmodified raw estimates alongside proposed corrections. Document what changed, the cost, the remaining contradiction and a verified viewer link.
