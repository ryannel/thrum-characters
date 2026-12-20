# A calibration check without a fitted surface

[Study](README.md) · [Earlier silhouette bounds](experiments.md) · [Source inconsistencies](bounds.md)

The original positive affine conversion of each depth image uses a scaffold recovered without ranges. An error in that surface could make an otherwise sound pair of views disagree. This diagnostic estimates the conversion from the source range codes and other silhouettes. The recovered rigid cameras stay fixed. No candidate vertex, landmark, other depth image, local shift, anatomical label or corrected outline enters this calculation. The original GLB scores and all their reference pixels remain unchanged.

## Independent observable

Let A and B be two cameras with unit directions a and b pointing towards their observers. Define t along their cross product and q along the component of a perpendicular to b. In a strip of fixed t, the maximum coordinate along q equals the outer edge of B seen towards A. That point is visible in A. Any occluder in front of it along the A ray would have a still larger q coordinate in the same strip. The statement also holds with a disconnected silhouette and self occlusion. It assumes complete framing, an opaque static subject, calibrated poses and common exterior support.

Let D be the range code at a pixel centre of A, o its world point at camera depth zero and s = q · a. Its contribution to this maximum is q · o + s × (k D + h), for one slope k and intercept h per image. The target is the maximum of q at the foreground centres of B. The source maximum uses the valid depth centres of A. Both maxima use the same strips, two coarser-pixel pitches wide in world units. Count empty and cropped strips separately. Do not compare a missing strip as a match.

Minimise absolute differences pooled at equal total weight per witness. At each slope the best intercept is a weighted median. Check zero slope to expose an uninformative fit. Use a positive global slope for a valid measurement. Record any solution at the search limits. Keep the camera offsets, the original reconstructed scaffold calibration and its uncertainty available. Repeat on the same grids even if the outcome is worse.

## Tests fixed before reading the alternatives

1. Render an irregular solid, a subdivided head and a full body with overlapping limbs. Give the estimator intentionally scaled and shifted ranges. Measure its prediction error on the actual distances, including a change of world units. Include tilted cameras and wrong poses. Verify the limiting cases of a known strip maximum, a parallel view and constant depth.
2. On the four level main cameras use two separate estimates per image. Fit the four diagonal level outlines and predict both perpendicular level outlines. Reverse those roles. Never use an opposite direction as parallax. Use the same rule for all subjects. Neither auxiliary portrait nor pole image supplies a training outline.
3. Fit on the ordinary packed grids. Evaluate predictions on native source pixels and native silhouettes. Report median absolute discrepancy, P95, signed median, coverage and fraction within the unchanged depth tolerance. Include full original row counts, source omissions, cropping and both signs of disagreement. Compare the same strips across alternatives. A colour silhouette can be used as an outline even when rejected for pigment.
4. These are witnesses held out of the additional scale calculation. The recovered poses already used the main outlines. This is neither a fresh identity nor a new independent test of the camera poses. Gains on maximum depth alone cannot establish the intervening shape. Check the effect of slope on the agreement between measured normals and depth gradients. Treat a flat, clipped or weakly constrained solution as such.
5. Keep these alternate gauges out of the study scorecards. Only consider a separate shape experiment if both people show transferable improvement against unused outlines with plausible positive scales, without increasing the typical depth to normal discrepancy. No new capture, publication, retuning of tolerances or re-ranking on changed targets.
