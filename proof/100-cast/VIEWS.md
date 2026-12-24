# Nessa · fitting one moving mouth across cameras

24 December. Development on generated adult portrait crops. Start at [the calibrated arches](ORAL.md), [tongue](LINGUAL.md) and [camera split](ANGLES.md). Input rights follow [the study](README.md). Local fits and evaluation cost $0 extra. Synthetic H3 observations are charged once on the third Canadian lease. Holdout characters were not used.

## Method

* Reopen the current editable cage. Pair neutral and moving landmarks in every registered training camera. Sample profile contour intersections in perspective at fixed scanlines. Fit a shared 3D field with a mixture of Gaussian kernels, directional projection constraints, robust reweighting and a weaker mirrored prior on the unobserved side. Preserve the orbits and the rest identity. A view with no reliable landmarks still supplies the silhouette. No fitted weight is learned from reserved views.
* Observe upper and lower enamel edges where possible. Measure the actual projected rigid incisors through the driven jaw arc at 13 openings. A close smile uses an inferred 1.5 mm overlap when the lower edge is hidden. Bite requests the closed bone. A labiodental target allows some space for the tucked lower lip. This is a geometric prior. Independent upper and lower jaw translations per image are excluded.
* Resolve broad motion against both the cage and the subdivision limit. Couple adjacent layers around a narrow crease that would otherwise shear through itself. Apply pressure from the fixed dental anatomy and preserve signed area. Store the remaining skin motion separately in the action's editable corrective key. Always play the complete recipe.
* For OO measure the dark central region at native resolution in physical coordinates. The detector landmarks span almost the whole mouth. The visible opening occupies about 41% (14.15 by 4.83 model mm). Couple the wet margins over one variable opening and move the inner lining and dry roll together. Reject ambiguous tooth or tongue occlusion.
* For transition testing sample the bank pairwise. Solve for a minimum-norm set of nonnegative release amplitudes that clears the sampled arcs including rest. The driven key is zero at both endpoints. Check all arcs again and independently audit intersections after reload. [Research on moving commissures and cheeks](https://pubmed.ncbi.nlm.nih.gov/36171175/) reinforces the need to inspect both as a unit. The [sticky lips study](https://etheses.whiterose.ac.uk/id/eprint/28180/) motivates testing separated and sealed portions of the same mouth. Our geometric release term is not a fluid or muscle simulation.

## Failures and observations

The first smile fit in `vd1` reduced its whole deformation to 20% to avoid intersecting triangles in one tight cheek fold. The coupled field in `vd2` let the corners travel roughly 6 mm farther back. The lower incisors now sit behind the upper edges but still show too much. With just landmarks, OO became a slit and exposed upper incisors from below. `vd3` corrected the central opening but caught the lips mid-motion in 3/152 cage samples. The `vd4` release cleared 152 samples at both levels zero and two. A first tooth display attempt drove simultaneous retraction, funnel and upper roll. 44 pairs of skin triangles intersected. Constraining the incompatible actions when fitting a retracted bite cleared the endpoint. The old arch-only control bank also cleared all 152 states at levels three and four in 220.55 and 736.64 seconds. Those finer tests do not cover the new actions.

`vd8` solves smile, sad, AA, OO, bite, EE and labiodental in 11.41 s. `vd8a` adds the automatic release in 6.45 s. The largest extra mid-arc separation is about 0.19 mm. The independent reopens cleared 209/209 contact samples at level zero and again at level two (16.92 and 129.89 s). The moving, relit mouth check took 61.15 s for 153 samples and recorded no crossing. The high-resolution clay reveals a sharp rolled edge, faint dry lip texture, uniform crown shapes, excessive darkness in the corners and little corrugation on the upper lip. A labiodental photo fit alone is insufficient to certify incisor contact.

## Previously seen regression views

The split predates fitting. These camera tests have been viewed before. They cannot establish transfer to another person. `bearings100.py` now measures the original material samples on the actual reopened subdivision output, including drivers and geometric displacement. The original implementation reconstructed the control basis from an earlier master, giving a slightly optimistic 5.454 mm smile estimate in `angle8`. The corrections below replace that estimate. Comparisons are within each row. The profile measures 311 rows of contour change relative to neutral. The oblique view measures projected landmark motion across the face. Both are RMS in model millimetres.

| Bearing | Previous `fold9` | New `vd8a` |
|---|---:|---:|
| Smile, left three-quarter | 5.936 | 5.525 |
| Sad, left three-quarter | 1.641 | 1.393 |
| AA, right profile | 3.394 | 2.684 |
| OO, right profile | 3.465 | 2.071 |

The smile and frown still have weak cheek and upper-face motion. The mouth looks too flat from the side even at rest. The profile photos place the lip corners far behind the initial template. Follow by testing an arch-relative warp of the entire perioral patch and calibrate actual crown exposure as well as silhouette.

## Offline replay

Use the environment from [ORAL](ORAL.md), `palate2` and a fresh cache. Reuse verified records where present. `--actions` omits reserved cameras by default.

```sh
$p $s/face_angles.py --actions smile sad aa oo bite ee labial
$p $s/perform_views.py --master palate2 --label vd8 --actions smile sad aa oo bite ee labial
$p $s/release100.py --master vd8 --label vd8a
for l in 0 2
do
  $p $s/articulation100.py --label vd8a --level "$l" --extra
done
$p $s/motion_arc.py --label vd8a --level 1 --steps 16 --movie 552 --states rest bite smile ee labial oo aa sad rest
$p $s/bearings100.py --master fold9 --label eval9 --level 2
$p $s/bearings100.py --master vd8a --label eval8 --level 2
$p $s/lens_room.py --label check8 --action smile --masters palate2 vd8a
$p $s/take_pose100.py --label vd8a --state smile --tag oralright --part mouth --light -61 --yaw 32 --pitch -5 --size 748 --samples 18
$p $s/take_pose100.py --label vd8a --state oo --tag oralfront --part mouth --light 65 --yaw 4 --pitch 7 --size 748 --samples 18
$p -m unittest tests/test_cast_performance_views.py
```

Inspect `.cache/sculpt98/nessa/{eval9,eval8}/{left45,right}_pairs.jpg` plus `vd8a/{Nessa.blend,oralright.png,oralfront.png,acting_motion1.mp4}`. All original RGB and generated data remain private. The new action recipes do not automatically replace the old animation tracks in a copied master.
