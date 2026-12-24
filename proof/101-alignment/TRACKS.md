# Which pieces of skin moved?

24 December 2026. [Three development actors, same measures](http://127.0.0.1:5301/?study=tissuecast3&motions=smile&find=forehead) · [Nessa, travel and support](http://127.0.0.1:5301/?study=skinpair3&case=smile%2Ffront&region=forehead) · [Nessa, 3D strain and projected error](http://127.0.0.1:5301/?study=skinpair3&case=smile%2Ffront&plate=detail) · [Older development face, sensitivity](http://127.0.0.1:5301/?study=seebstrain3&case=smile%2Ffront&region=forehead.R&metric=relative). The local desk needs the private cache.

## First finding

Following marks through a smile suggested about 5 mm of travel on the right upper cheek in front and virtually none at three quarters. The two cameras had sampled different sites. A pilot at 858 pixels paired three sites beside the nose by mutual proximity on the neutral 3D mesh, all within 3 mm. Their median rises in front and at three quarters were 2.58 and 1.84 mm. Projecting the rig into those cameras gave 3.33 and 3.18 mm. The small sample can direct inspection. The stricter detector below retained too few comparable cheek sites for a regional verdict. Do not prescribe a little less movement on every cheek from this example.

Even good texture tracks can follow drift in generated imagery. For the right forehead during the frontal smile, the following median errors come from separate before and after comparisons. Smaller is better. Vertical strain is the absolute error of the change in short, mostly vertical lengths in 3D, in percentage points.

| Actor | Tracks | Travel in image, mm | Travel relative to crown, mm | Vertical strain, pp |
| --- | ---: | --- | --- | --- |
| Nessa | 214 | 1.06 → 0.21 | 1.66 → 0.86 | 4.65 → 0.74 |
| Development A | 32 | 1.28 → 0.38 | 0.90 → 1.32 | 5.76 → 4.05 |
| Development B | 123 | 1.06 → 0.22 | 0.45 → 1.13 | 2.06 → 1.90 |

The second comparison reverses the direction of the result for both development fixtures. On B the median projected shift of 190 visible cranium points was roughly 1.25 mm right and 0.41 mm up. A change to a brow control could absorb a camera or image-edit offset into the skin itself. The crown may also move. Keep all three results visible, check [fine relief](DETAIL.md) and [line position](LINES.md), and look for the same signal around the brow on the other side. The [chin](http://127.0.0.1:5301/?study=skinpair3&case=smile%2Fright45&region=chin) still has 4.73 mm median travel error in the three-quarter smile. Seven marks with two-view support have 4.71 mm error, up from 2.91 mm.

This study compares `blade4` to `bound1` on Nessa (many interventions) and stock to refined on the two earlier development fixtures. No new blind identity was opened. The reference images are synthetic and the range and normal fields come from these images. A measured change in skin length is evidence about the surface. It cannot identify a muscle contraction, stiffness, force or the position of internal anatomy.

## What the tests actually measure

[Dynamic strain imaging](https://pubmed.ncbi.nlm.nih.gov/25426394/) and [skin strain distribution in facial actions](https://www.jstage.jst.go.jp/article/mej/advpub/0/advpub_23-00189/_article) motivate following material, including changes in distance. [Simulation-aided strain estimation](https://research.nvidia.com/labs/prl/publication/klar2023simulation/) offers a different source of constraints. This experiment uses no weights or data from those studies.

* Find distinct features on the registered rest portrait. Initialise independent forward and backward DIS flow and refine by Lucas–Kanade. Reject poor return, local disagreement, low texture contrast, weak band-pass correlation and nearby competitors. Recheck matches that claim translation against the original location. The votes are heuristic. A quiet mark can genuinely be quiet, be copied into an edit or come from lighting. A silhouette, featureless patch or hidden interior can be unresolved.
* Bind rest sites to the template used for camera calibration. Restrict matches across views to mutual nearest sites within the same region and 3 mm, with more than 22 degrees of ray separation from parallel or antiparallel. From a measured finite displacement derive two linear equations for the 3D translation using the end pixel in the perspective denominator term. Project each solution along the intersection of the observable planes. Only that one component is shared. Budget 0.9 mm plus 0.22 times the site separation in mm. At least one agreement and no disagreements are required for the paired channel. Never use the candidate mesh to pick this support.
* In the reopened sculpt bind the corresponding ray to its triangle in the neutral pose. Advect its perspective-correct barycentric weights. Check the first hit in the posed depth buffer to avoid following material occluded by a fold, eye, or lip. Retain the lost cases. Record raw vector error, signed upward travel and the travel relative to median cranium translation on each side of the comparison. The latter requires 20 visible points and 90% retention, and does not undo rotation. Keep the anchor statistics on hover.
* Compare normal change and range along the respective paths after subtracting one additive range offset per exposure on the same broad skull reference. Lift pairs of tracked positions through each of the two depth estimates. Measure relative change of length over 5 to 11 mm chords both on screen and in 3D. Exclude long depth jumps and cross-region links. Do not call a perspective change a stretch. These are local chord lengths, not a continuum strain tensor. The colour map is thinned for legibility. The raw marker, link and camera pair tables are in the private run folder.
* Show a measurement only with six samples and at least 48% retained. Treat each declared tolerance as a development convention. Camera, region, sensor and actor results are correlated. Regression compares the same station identities across versions. Lost measurements count even when the new set is larger. Review every source conflict before using the observations as fitting constraints.

## Reproduce

Use the [study environment](README.md#reproduce-the-first-comparison), the cached actors from [transfer](TRANSFER.md) and fresh output names. Images and ledgers remain local. Measure new branches against a freshly evaluated baseline with the same code, camera set, subdivision and sources. The two fixture turns were omitted from their expression fitting. Here they are known development observations. The combined cast matrix preserves gaps in the different view sets.

```sh
$p -m unittest tests/test_markers.py tests/test_material_motion.py tests/test_inspection.py
$p $s/travel_check.py blade4 rawx
$p $s/travel_check.py bound1 latestx
$p $s/history.py publish headx latestx --before rawx
for id in a b
do
  for rig in stock refined
  do
    $p $s/travel_check.py "$rig" "motion$id$rig" --fixture "fixture${id}dev1" --actions smile aa brow
  done
  $p $s/history.py publish "links$id" "motion${id}refined" --before "motion${id}stock"
done
$p $s/cohort.py castx headx linksa linksb --gate
```

The gate fails. In order improved, stable, regressed, lost, unmeasured, Nessa had 452, 1193, 159, 19, 1479. A had 134, 642, 39, 0, 1165. B had 112, 592, 45, 7, 895. Counts are within the individual ledgers. The cast union has additional absent cases. Both high views on Nessa and the smile turn on B were rejected. Nessa runs took 30.40 s and 34.87 s. A took 9.55 and 8.53 s, B took 9.12 and 11.78 s. Zero new paid work. Repeating the analysis produced identical images. Tests include stretch, illumination, angle, actual camera perspective, occlusion, a disappearing anchor, disagreement and a known frozen region.
