# Can the outlines alone rule out a point?

[Study](README.md) · [Test design](outline-protocol.md) · [Every camera](outline-test.csv) · [Native unfilled masks](cells.md) · [Implementation](../../pipeline/depth/visual_hull.py)

The apparent contradictions depend heavily on the bottom cut. On Arun’s saved sheets, 1,719,136 rays fail at the chosen allowance when the visible bottom edge is part of the shape. Permitting an unlimited extension downwards removes every failure on these convex outlines. The complete native masks and the depth intervals provide a stronger test.

Start with every interior source centre. Let its depth vary over the whole real line. Enclose each witness silhouette in its convex hull. Every outer edge gives a supporting line. Projected back into 3D that line gives a plane parallel to the witness rays. Expand it by 1 + √2 pixels. Drop any support facing out of a touched image edge. For the open version also drop every plane that would prevent a continuation down in world space. A failed ray cannot fit even this enlarged volume. A possible ray can still land in a concavity or be hidden by another surface.

## Sensitivity to the neck cut

Sum over all ten source panels. No masks from the supplementary portrait enter the test. Each group uses the indicated witness cameras, excluding the source. T is 2.896 mm per witness, a diagnostic allowance in the detector plane. Frame uses all ten directions. The remaining columns use the open version. The final two columns identify the largest violation after the pixel allowance, before adding T.

| Person | Sheet | Frame T | Main T | Ring T | All T | All 2T | Largest gap at | Gap mm |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Orla | [saved](orla/saved-outline-test.json) | 169,087 | 17,129 | 18,544 | 35,139 | 26,265 | above | 34.21 |
| Orla | [direct](orla/direct-outline-test.json) | 153,530 | 0 | 43 | 3,967 | 1,443 | front | 12.75 |
| Arun | [saved](arun/saved-outline-test.json) | 1,719,136 | 0 | 0 | 0 | 0 | right45 | 2.69 |
| Arun | [direct](arun/direct-outline-test.json) | 1,456,604 | 0 | 0 | 1 | 0 | left45 | 2.93 |

Every failure at 2T survives allowing a T-sized displacement of the source point as well as T on all witness edges. Each unit normal can change its projection by at most the length of this displacement. The table counts the entire source interior. The [ledger](outline-test.csv) also gives the subset with source depth.

## A certificate without a depth value

On a given source ray, a plane either supplies a lower bound, an upper bound or a condition independent of depth. Combine a lower and upper plane with positive weights summing to one so their coefficients of ray depth cancel. A positive residual is then a violation at every depth. One parallel plane can already suffice. The maximum over the source region occurs at some vertex of its image hull because these combined residuals are affine. Each saved result includes the source pixel, both cameras, outward normals, weights, contact pixels, padding and an independent linear programme.

In [Orla’s saved high view](orla/saved-outline-test.json) pixel (150, 2542) is near the lower edge. The below and right 45° masks supply contacts at (168, 2543) and (191, 2543). Weights 0.90780 and 0.09220 cancel the unknown depth. The required common outward slack is 34.21 mm, or at least 17.21 mm if the source can move by the same allowance. This example reflects a framing problem near the base. It gives no evidence of a 34 mm skull error.

## Clean and misplaced cameras

The [known control](control/outline.json) renders four main, four diagonal and two pole cameras per object. Shift the front camera by 17 pixels to check sensitivity. No masks, source depths or geometry change.

| Shape | Interior | Frame failed | Open failed | Shifted front failed |
| --- | ---: | ---: | ---: | ---: |
| Solid | 1,006,176 | 0 | 0 | 3,212 |
| Head | 1,282,840 | 0 | 0 | 2,440 |
| Body | 505,756 | 0 | 0 | 1,180 |

An [independent small control](../../tests/test_depth_visual_hull.py) intersects the one-dimensional intervals at every pixel. A second compares each extremum to a linear programme. Two oblique outlines can reject a box that either alone permits.

[Unit checks](checks/visual-hull-tests.txt) · [Known scenes](checks/outline-control.txt) · [All cameras](checks/outline-observed.txt) · [Verification](checks/outline-report.txt)
