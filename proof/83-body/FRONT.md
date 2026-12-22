# Orla’s first hollow surface

22 December 2026 · [Inspect the original front error](http://127.0.0.1:5204/sculpt/?band=0&err=normal&mode=errors&qa=4cf070b3facf242d130a928593ab746a45d2d254f20907d7e6347638b649308b&region=head&source=normal&step=1&walk=671e4ff62d69d1a5abb0262bd4e5f750d411faf85c4ac40661173f048c3a4825&x=0.002652727272727362&y=-0.3939539393939394&z=4.3). This study uses one photograph, `blend48`, and the [existing first-step test](ORBIT.md#check-the-incoming-view-before-advancing). Keep the original witnesses fixed. No later camera or holdout enters the fit. Depth in millimetres assumes the design height of 1.71 m.

## Can one sheet reproduce both fields?

Run from the root with the archived photo, original Sapiens2 fields and its same-image windows.

```sh
THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_front_observe.py --check
```

[Measured inputs](front-evidence.json) · [Derivation and replay](h3_front_observe.py). The 5,632 × 8,448 image currently supplies a 682 × 1,023 whole-body prediction. The registered comparison has 1,364 × 2,046 pixels. Its outline comes from the photo at that grid. 653,464 pixels are on the body. Of those, 645,092 have a field estimate. The rest are unsupported even when the mesh covers them.

On the regular range grid each incident triangle at an interior vertex has at least one horizontal or vertical image edge there, whichever diagonal splits the quad. Its normal must be perpendicular to that edge in 3D. For each of the four possible edges, take the angle between the predicted normal and the nearest perpendicular direction. Keep the **smallest** of these angles. Even this generous lower bound exceeds 5° at **384,937 of 632,376 interior samples** if depths stay exact. With a ±1 mm allowance at both ends of each edge the bound still exceeds 5° at 1,651 locations. The worst is 76.63° at (855, 569). These neighbourhoods can overlap. They rule out simultaneous agreement everywhere on this grid. They do not give a minimum number of failed rays on an arbitrary mesh.

The earlier [head conflict](ORBIT.md#can-both-normal-estimates-be-right) has a large systematic component. Fit one rotation to the crop directions on alternating 96 × 96 blocks, then use the other blocks for the table. The image coordinates stay fixed. No rotation enters the original score.

| Window | Fitted pitch component | Median disagreement before | After |
| --- | ---: | ---: | ---: |
| Head and neck | +9.86° | 9.62° | 2.95° |
| Hand A | −4.74° | 6.19° | 5.05° |
| Hand B | −2.05° | 5.90° | 3.83° |
| Foot A | −11.64° | 9.61° | 1.93° |
| Foot B | −11.94° | 9.77° | 1.98° |
| Torso | +3.63° | 3.30° | 1.28° |

The apparent rotation changes sign between head and feet. Both predictions share the same photograph and network. Better agreement only measures consistency. Neither reading proves the physical orientation, or recovers the underside of the jaw.

## Pose margin

The shortest clear span along eight lines joining neighbouring distal finger segments is about 25 native pixels, 6 in the registered outline and 3 at the original prediction size. The narrow point between the upper thighs after they separate is 9, 3 and 1 pixel respectively. At the smallest size 22 rows have fewer than three clear pixels. The native measurement uses a local warm-colour test. It is an estimate on those lines only. The exact silhouette check uses the registered mask.

Keep the current photograph fixed for diagnosis. For future capture, start with a slightly wider stance and modestly splayed straight fingers, palms facing the lens. Verify a continuous gap on the actual model input. A practical trial target is at least six pixels at the closest measured approach past the webbing and thigh opening. The target needs testing. Changing the pose on only one camera would introduce a new registration problem.

## What survives the first stamp?

[Compare the range copy against the original](http://127.0.0.1:5204/sculpt/?walk=3ad04dc023ca38b17466e9ee684859bf8c7b702b170ecdb54e1d3ce842339b95&run=literal&step=1&region=head&x=0.002652727272727362&y=-0.3939539393939394&z=4.3&mode=clay&before=1&field=normal) · [Compare errors at 5°](http://127.0.0.1:5204/sculpt/?walk=3ad04dc023ca38b17466e9ee684859bf8c7b702b170ecdb54e1d3ce842339b95&run=balanced&step=1&qa=dfd6f16dace39ac040065bff7be97e19704264ea73288e16c147ff1d52924e71&region=head&x=0.002652727272727362&y=-0.3939539393939394&z=4.3&mode=errors&err=normal&before=1&band=0). Use the bottom row to change one fit at a time. **Before** shows the earlier body fit at this exact camera. **Normals** in the sculpt pane uses the surface. The error display uses the first hit triangle, including missed rays as failures.

| First hollow | Outline IoU | Depth within 1 mm | Triangle within 5° | 95th depth error | Interior bends over 50° |
| --- | ---: | ---: | ---: | ---: | ---: |
| Earlier body | 99.84% | 60.08% | 66.31% | 7.54 mm | 0.011 m |
| Unchanged range | 100% | 100% | 5.32% | 0 | 82.24 m |
| Head solver, 9 mm | 100% | 72.38% | 65.09% | 2.91 mm | 26.40 m |
| Measured neighbours, 20 mm | 100% | 66.92% | 82.10% | 3.48 mm | 27.14 m |
| Normal priority, 40 mm | 100% | 46.67% | 93.13% | 7.20 mm | 27.04 m |

Use the [head stamp](../../pipeline/sculpt/sequence.py) directly on a single open chart. Reload the GLB and compare all rays and actual face directions against the same original. Independently check the fitted height array against the projection and compare stored shading normals with normals computed from triangles. Each new chart preserves the supplied outline and its own fitted heights exactly. The unchanged range also reproduces every measured depth, but introduces diagonal grooves across the face. The [screened solver](../../pipeline/depth/integration/screened.py) trades depth for orientation agreement by fitting heights to adjacent measured directions. The screen length is an integration parameter. There is no spatial blur in this solver.

These are rejected controls. Even after suppressing most interior ridges through normal integration, long sharp edges remain close to the unsupported rim and under the jaw. The earlier, coarser fit has fewer such edges. Compare bend length with care when the grids differ. The measurements count true sharp features too. Keep checking both eyes, lips, fingers, chin and the entire outline. No method clears the original front test.

```sh
THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_front_review.py
THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_front_review.py --check
```

The first command writes a private proposal. The second audits the published [comparison](front-review.json). Keep the original witnesses when testing a new estimator.
