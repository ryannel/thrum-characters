# Which camera and which tooth?

**Keep the five smile views. Their mutual incompatibility is unproven.** Repeating the test with plausible focal settings moves the error near that of a known rigid subject under the same lens assumption. This does not resolve identity or demonstrate physical consistency. Separately, [two vowels contradict a fixed upper arch](../102-bearings/ENAMEL.md) at two bearings. Do not solve that across-expression disagreement by animating the upper teeth.

[Left comparison](http://127.0.0.1:5301/?study=headpose1&case=smile%2Fleft&plate=detail) · [Oblique loss](http://127.0.0.1:5301/?study=headpose1&case=smile%2Fright45) · [Upper skull alignment](http://127.0.0.1:5301/?study=headpose2&case=smile%2Fright&plate=detail). Switch between the evidence and both factors, then between versions. The plate shows overlap. The table shows the corresponding miss. Total enamel and agreement by tooth number answer different questions.

## Predict the edge of a visible crown

Use the [previously registered smile gaps](../101-alignment/GEOMETRY.md) with the new [neutral cameras](README.md). Independently triangulate a free position for each of seven apparent divisions from the other views, then measure its pixel residual in the omitted angle. Pool the squared Euclidean distances across all 24 observations. Also fit a quadratic arch with a shared spacing model and test a different starting tooth in each profile. Never move an individual image in this test. The gap where two visible outlines meet can slide over rigid teeth. A simultaneously fitted gap is easier to match than one held out of the triangulation.

| Assumptions in the neutral solve | All smile observations RMS px | Omitted smile view RMS px | Omitted visible gaps on known control | Omitted material on known control |
| --- | ---: | ---: | ---: | ---: |
| Historical lenses without refinement | 13.56 | 30.72 | 33.24 | 30.73 |
| Upper head trial, true lens for control | 10.41 | 18.56 | 6.63 | 0.00 |
| Original internal settings, 32 centres, normal, outline and eye | 7.95 | 16.43 | 7.24 | 1.79 |
| Centre of image and original focal lengths | 7.56 | 15.63 | 7.08 | 1.16 |
| Centre of image and 8,400 px focal length | 6.64 | 12.22 | 11.19 | 7.38 |
| Centre of image and 3,500 px focal length | 5.21 | 9.91 | 13.82 | 9.61 |

The last four control rows begin with perturbation one. The foreground and normal residuals in the portraits suggested testing the second and third of those four rows against the smile. The 3,500 px setting is included as a counterexample after examining the entire sweep. Its neutral contour RMS averaged 1.03 nominal mm and its typical normal disagreement 6.10° versus 0.77 and 5.02° with 8,400 px. It would be easy to select the shortest lens after seeing the smile. That is a poor criterion for a general camera. Leaving both profile pupil observations out at 8,400 px gives 11.94 px instead of 12.22 on the smile. The apparent pupil centre in the left neutral profile then misses by 2.86 instead of 0.48 nominal mm.

The known head and the photograph have different noise, skin texture, cameras, foreground masks and dental measurements. Comparing the two tests expresses sensitivity, without inferring a statistical confidence interval. There is only one development subject here. In this experiment a shift of the assignment in either profile never improves the quadratic fit. In [previous tests](../101-alignment/SHARED.md) a rank shift beat the correct answer on a rigid control. Never commit a tooth number based on this alone.

## What changes in a render

Reopen `slip3`. Carry its rest and smile through the same smooth field. Fit one rigid transform per globe and per dental assembly at rest. Apply those same transforms to the moving parts in the smile. The gums are separated by their recorded motion. The example uses a moving lower jaw and a stationary upper row. Reject a moving maxilla. Keep the same original crops, jaw performance and reference registration.

A global 3D similarity changes the coordinates, even when every projected pixel is identical. Before combining the old shape with new cameras and vice versa, [align in 3D](../../pipeline/inspection/frame_change.py). Verify both poses and every camera still project to within 0.0000001 px. Repeat on the neutral skin above the chin, then on the upper head alone. With the broad frame, the best similarity scale was 1.041 and the remaining difference was 6.87 nominal mm RMS. With the upper frame it was 1.012 and 5.59 mm. Neither region is a real measurement of a skull. The field has a minimum sampled volume ratio near 0.55 and a peak displacement coefficient of 27.2 mm. These are large changes to investigate before authoring a rig.

| Overlap at the provisional upper tooth number | Old | Camera only | Shape only | Joint |
| --- | ---: | ---: | ---: | ---: |
| Left profile | 0.6% | 19.4% | 1.0% | 49.7% |
| Right profile, rounded | 3% | 9% | 5% | 31% |
| Front, rounded | 90% | 55% | 75% | 88% |
| Oblique, rounded | 58% | 31% | 32% | 57% |

With the upper frame the left camera-only and shape-only results are about 25% and 1%. Inspect the original views, labelled teeth and both lighting directions in the private folders. The erroneous long cheek crease, narrow central incisor and pointed upper lip survive. The near pupil at each profile changes from hidden to visible. With the earlier `glass1` trial the right neutral centre misses by just 0.11 mm yet visible pupil area is 0.79 mm² against a dark component of 3.05 mm². The eye is an engraved surface at this point. It has no separate refracting cornea. A dark patch is not necessarily the complete entrance pupil.

The viewer scores visible surfaces and the unoccluded row independently. Whole enamel, labelled enamel and incursion into the segmented cavity give 30 correlated measures. Six improve and **24 regress**. Both crossed comparisons reject promotion. Never install this field directly. The photographs, original sculpt and approved camera records remain unchanged.

## Reproduce

Start with the [offline commands and the four lens grids](README.md#replay). `arch104.py --lenses` reads the named grids and verifies each trial receipt. The replay assumes the grid names in the previous study. For another run, retain the pinned input grids and give the outputs fresh labels. `separate104.py` appends 0 through 3 to its prefix and stores viewer records under `.cache/review101`. The last publish below intentionally returns 2 if the comparison regresses.

```sh
a=proof/101-alignment
$p -m unittest tests/test_frame_change.py
$p $s/arch104.py gap2 --lenses
$p $s/predict104.py orbit3 recorded inspect1c1 inspect1c7 inspect2c1 inspect2c7
$p $s/smile104.py angle3 orbit3 recorded inspect1c1 inspect1c7 --titles Previous Recentered Common_lens --light -60
$p $s/predict104.py orbit5 recorded cam_inspect1c7 form_inspect1c7 inspect1c7 topcam_inspect1c7 topform_inspect1c7
$p $s/smile104.py angle5 orbit5 recorded cam_inspect1c7 form_inspect1c7 inspect1c7 --titles Previous Camera_only Shape_only Joint --light 55
$p $s/smile104.py angle6 orbit5 recorded topcam_inspect1c7 topform_inspect1c7 inspect1c7 --titles Previous Camera_only Shape_only Joint --light -55
$p $s/separate104.py sitestep1 orbit5 angle5
$p $s/separate104.py sitestep2 orbit5 angle6
$p $a/history.py publish headpose1 sitestep13 --before sitestep10
$p $a/history.py publish headpose2 sitestep23 --before sitestep20 --gate
```

An earlier setting included depth. Reproduce the small pupil failure with `trial104.py glass1 photo --points 32 --sigma 32 --spread 3 --iters 18 --pupil 6`. Repeat as `glass2` with `--omit left right`. Run `predict104.py orbit2 recorded glass2 glass1`, `smile104.py angle2 orbit2 recorded glass2 glass1 --titles Previous No_side_pupils All_pupils --light 50` and `summary104.py joint1 orbit2 angle2 --index 2`. On the first local plate the corresponding headings abbreviated this distinction to profiles. Both settings use all five neutral images. Only the two pupil labels differ.

The lens comparison took 29.84 s, the six-way prediction 31.70 s and the two lighting passes 28.55 and 28.54 s. The first viewer check caught a missing diagnostic field. Fixed the newer report's display by checking the named rules before rendering source-specific controls. After reload, desktop, detail, coverage and mobile passed. No new spend or rental. Hidden camera and held identities untouched.
