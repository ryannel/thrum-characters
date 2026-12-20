# Constraining the shape with opposing outlines

[Study](README.md) · [All cameras](hull.csv) · [Regions](hull-regions.csv) · [Gains and losses](transitions.md) · [Replay](reproduction.md)

The saved Orla fit still projects too far forward even when its frontal section narrows. A broad correction using both silhouettes cuts the two offsets from 5.08 and 4.84 mm to 2.70 and 2.57 mm. The width stays 20.2 mm. The resulting tip is too far back for many frontal depths. The replacement sheet also loses 4.80 percentage points across the back relative to its checked parent. This experiment stays separate from the ordinary command.

![Matched profiles through the opposing-outline experiment](orla/saved-opposed.jpg)

[Orla replacement](orla/direct-opposed.jpg) · [Arun saved](arun/saved-opposed.jpg) · [Arun replacement](arun/direct-opposed.jpg) · [View in 3D](http://127.0.0.1:5202/?person=orla&build=ten-hull&view=left)

## How two outlines constrain a displacement

The [paired constraint](../../pipeline/depth/silhouette.py) uses the four main source masks. Pair reciprocal nearest opposite axes more than 90° apart. For each vertex, measure the exterior distance to the eroded silhouette in each camera. Allow for the erosion and pixel footprint before testing a gap. Only request motion if both gaps exceed the original absolute depth tolerance. Both image gradients enter a single 3D solve, weighted by area, input confidence and pixel pitch. A cropped field supplies no evidence outside its frame. Neither the tip nor the measured row enters this calculation.

For the spatial prior, measure changes in the difference between the two [repeated depths](correlation.json) at horizontal and vertical separations in each camera. Sample centres about one hundredth of a pupil span apart and keep native spacing for neighbours. Take the first sampled distance where the median absolute change reaches the median absolute deviation of the difference field. 9 of ten views cross within one span. The underside is right-censored. Both middle ranks are known, giving 40.039 mm, or 0.6406 spans. This estimates a length for smoothing the broad displacement. It does not change any score tolerance.

### Pilot choices on Orla’s saved sheet

All changes below are in percentage points relative to the checked ten-view export. Width and offsets are model mm at the original 19 mm section and two fixed profile rows. Positive offsets extend too far forward. The pilots use restored full-resolution skin positions and the parent eye surfaces. Only trial 6 was carried through export and transferred. Its stored skin positions match its pilot exactly.

| Trial | Constraint | Width | Left mm | Right mm | Front Δ | Left Δ | Back Δ | Right Δ | Portrait Δ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | All outside | 20.0 | 2.18 | 2.06 | -1.186 | -1.492 | -6.686 | -1.287 | -1.886 |
| 1 | Graded plus restraint | 20.2 | 3.63 | 3.40 | -0.242 | -0.237 | -1.348 | -0.009 | -0.682 |
| 2 | All plus restraint | 20.2 | 2.59 | 2.47 | -0.795 | -1.045 | -4.570 | -0.632 | -1.086 |
| 3 | Paired outside | 20.2 | 2.49 | 2.37 | -0.659 | -0.592 | -2.631 | -0.114 | -1.112 |
| 4 | Paired plus restraint | 20.2 | 2.70 | 2.57 | -0.565 | -0.134 | -0.524 | -0.003 | -0.988 |
| 5 | Coupled | 20.2 | 2.80 | 2.68 | -0.550 | +0.064 | -0.147 | +0.161 | -0.921 |
| 6 | Coupled after correction | 20.2 | 2.70 | 2.57 | -0.386 | +0.502 | +0.685 | +1.064 | -0.890 |
| 7 | Shorter prior, graded | 20.2 | 3.32 | 3.19 | -0.244 | +0.551 | +0.747 | +1.120 | -0.618 |
| 8 | Shorter prior, graded, votes | 20.2 | 3.42 | 3.19 | -0.146 | +0.461 | +0.610 | +0.999 | -0.756 |

Trials 0 and 2 use any exterior excess. Trial 0 permits up to six steps with backtracking. Trial 1 requests a graded change for a single violation above tolerance. Trials 3 and 4 require the pair. Trials 1, 2 and 4 also restrain motion near accurate source depths. Trials 5–8 include the full coupled range, relief and normal equations with a soft reserve on earlier inliers. Trials 0–5 start on the checked surface. Trials 6–8 start on the [coverage correction](retention.md). For trials 7–8 the distance prior is 31.85 mm, from the planar half-correlation calculation. They grade the excess by 1 − (tolerance / smaller gap)². Trial 8 also uses the [native votes](peers.md).

I selected trial 6 for its reduction in forward projection while retaining the smaller frontal width and improving both profiles and the back on depth. The sheet front and separate close-camera score on that same supplemented fit fell. Trial 0 pushed the profile farther back at a much larger cost to rear depth. This is an exploratory choice. Both identities had already been studied.

[Distance log](checks/correlation.txt) · [First pilots](checks/hull-pilots.txt) · [Replayed pilots](checks/hull-trials.txt) · [Measurements](orla/hull-trials.json) · [Design](hull-design.json)

## Can the same outline equations displace a correct surface?

On the [500-control problem](control/hull.json) a single deliberately cropped mask contributes no paired constraints to the true geometry. The inflated start violates both pairs. The first update includes the broad prior. Bounded iterations then use the coupled equations and the current iterate as the inlier reference. They retain the paired constraint, release the broad prior and use only the four main cameras. The final comparison reloads the actual exported GLB against [premeasured precision](control/hull-precision.json).

| Camera | Active sites | Initial pass | One step | Export pass | Measured | Worst mm | Limit mm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| front | 159 | 0 | 0 | 44,139 | 44,139 | 0.0000648 | 0.0003209 |
| left | 143 | 0 | 0 | 55,655 | 55,655 | 0.0000420 | 0.0002023 |
| rear | 159 | 0 | 0 | 44,139 | 44,139 | 0.0000935 | 0.0002081 |
| right | 143 | 0 | 0 | 55,655 | 55,655 | 0.0000534 | 0.0002556 |
| held | held | 0 | 0 | 48,375 | 48,375 | 0.0000582 | 0.0002188 |

The raw linear system returned 6.64e-18 mm on the correct input from tangent roundoff. Even after storage a coordinate near zero changed by 2.57e-22 mm. The bounded solver rejected the change. The true shape moved by exactly zero in both stages. The real photographs use one linear proposal with the coverage and contact checks. They do not receive the clean problem’s iterative recovery or its known deformation basis.

[Initial assertion](checks/hull-control-float.txt) · [After storage](checks/hull-control-stored.txt) · [Bounded result](checks/hull-control.txt) · [Control program](hull_control.py)

## Controlled feature recovery

The [same depth-only edits](response.md) pass through both fits. A coefficient of one reproduces the specified variation. The last two columns give the resulting median change in the core after the extra outline step. The portrait is an input on the saved fits and held out on the replacement fits.

| Person | Sheet | View | Raised before | Raised after | Recess before | Recess after | Raised mm | Recess mm |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Orla](orla/intervention/saved-hull.json) | saved | Portrait | 0.854 | 0.853 | 0.575 | 0.576 | 2.187 | -0.708 |
| [Orla](orla/intervention/saved-hull.json) | saved | Front | 0.854 | 0.853 | 0.575 | 0.575 | 2.189 | -0.709 |
| [Orla](orla/intervention/direct-hull.json) | direct | Front | 0.838 | 0.836 | 0.572 | 0.572 | 2.154 | -0.733 |
| [Arun](arun/intervention/saved-hull.json) | saved | Portrait | 0.857 | 0.858 | 0.565 | 0.566 | 2.248 | -0.755 |
| [Arun](arun/intervention/saved-hull.json) | saved | Front | 0.857 | 0.858 | 0.565 | 0.565 | 2.252 | -0.757 |
| [Arun](arun/intervention/direct-hull.json) | direct | Front | 0.867 | 0.866 | 0.555 | 0.555 | 2.265 | -0.770 |

The outline step restores 6,195 more measured intersections than the coverage correction without dropping a previously covered pixel. The response remains partial. A retained intersection can still give the wrong range.

[Orla edit output](checks/hull-edits-orla.txt) · [Arun edit output](checks/hull-edits-arun.txt) · [Validation](checks/revalidation.txt)

## Transfer to the other inputs

The opposing outlines pass improves depth on 12 of 16 main cameras, local relief on 16 and fine relief on 16. Across all 42 input cameras it gains 127,063 previously missing hits and loses none. Supported columns count only [uncontradicted pixels with independent support](peers.md). They never substitute for the results over all valid rays. Changes are in percentage points.

| Person | Sheet | View | Gained | Depth Δ | Local Δ | Fine Δ | Supported depth Δ | Local Δ | Fine Δ |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Orla | saved | Front | 3,766 | -0.386 | +0.567 | +0.404 | -0.069 | +0.671 | +0.269 |
| Orla | saved | Left | 721 | +0.502 | +0.720 | +0.368 | +0.419 | +0.791 | +0.249 |
| Orla | saved | Rear | 4,412 | +0.685 | +0.557 | +0.182 | +0.144 | +0.397 | +0.034 |
| Orla | saved | Right | 2,034 | +1.064 | +1.564 | +0.389 | +0.040 | +0.301 | +0.227 |
| Orla | direct | Front | 935 | +1.076 | +1.759 | +0.424 | +0.484 | +2.075 | +0.304 |
| Orla | direct | Left | 4,503 | -0.746 | +2.426 | +0.830 | -0.007 | +0.367 | +0.208 |
| Orla | direct | Rear | 1,504 | -4.800 | +0.848 | +0.088 | -0.078 | +0.487 | +0.152 |
| Orla | direct | Right | 5,029 | -0.968 | +4.069 | +1.031 | -0.020 | -0.145 | +0.002 |
| Arun | saved | Front | 4,794 | +1.057 | +2.363 | +0.559 | +1.328 | +2.616 | +0.251 |
| Arun | saved | Left | 3,601 | +0.445 | +1.697 | +0.640 | +1.286 | -0.026 | +0.624 |
| Arun | saved | Rear | 5,348 | +0.657 | +0.613 | +0.294 | -0.223 | -0.367 | -0.005 |
| Arun | saved | Right | 3,996 | +0.418 | +0.576 | +0.354 | +0.574 | +1.096 | +0.531 |
| Arun | direct | Front | 1,064 | +1.543 | +1.746 | +0.324 | +1.303 | +3.154 | +0.920 |
| Arun | direct | Left | 7,950 | +0.487 | +1.115 | +0.315 | +0.126 | +0.800 | +0.103 |
| Arun | direct | Rear | 1,139 | +0.663 | +0.620 | +0.332 | +0.554 | +0.312 | +0.159 |
| Arun | direct | Right | 1,819 | +0.135 | +1.411 | +0.262 | +0.079 | +0.932 | +0.167 |

The profile test uses the same fixed row definitions as the [coupled fit](profiles.md). Positive offsets mean the silhouette projects too far forward. All figures below are model mm.

| Person | Sheet | Evidence | Frontal width | Left offset | Right offset |
| --- | --- | --- | ---: | ---: | ---: |
| Orla | saved | [Score](orla/hull/saved-scores.json) · [Rig](orla/hull/saved.json) · [Profiles](orla/hull/saved-outlines.json) · [Support](orla/hull/saved-peer-scores.json) | 20.20 → 20.20 | 5.08 → 2.70 | 4.84 → 2.57 |
| Orla | direct | [Score](orla/hull/direct-scores.json) · [Rig](orla/hull/direct.json) · [Profiles](orla/hull/direct-outlines.json) · [Support](orla/hull/direct-peer-scores.json) | 18.80 → 19.00 | 0.92 → 0.92 | 0.51 → 0.61 |
| Arun | saved | [Score](arun/hull/saved-scores.json) · [Rig](arun/hull/saved.json) · [Profiles](arun/hull/saved-outlines.json) · [Support](arun/hull/saved-peer-scores.json) | 23.20 → 23.20 | 2.93 → 2.82 | 3.71 → 3.48 |
| Arun | direct | [Score](arun/hull/direct-scores.json) · [Rig](arun/hull/direct.json) · [Profiles](arun/hull/direct-outlines.json) · [Support](arun/hull/direct-peer-scores.json) | 22.40 → 22.00 | 3.79 → 3.23 | 5.35 → 4.79 |

### Close portrait held out from each replacement fit

Both fits use only the replacement sheet for ranges. These rows compare them with the same separately registered portrait depth, without adding it to the solve.

| Person | Version | Median mm | P95 mm | Depth % | Local % | Fine % | Coverage % |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Orla](orla/hull/withheld.json) | Checked | 3.63 | 30.34 | 41.76 | 37.78 | 58.12 | 97.88 |
| [Orla](orla/hull/withheld.json) | Opposing outlines | 3.67 | 30.38 | 41.13 | 38.37 | 58.41 | 97.89 |
| [Arun](arun/hull/withheld.json) | Checked | 7.91 | — | 22.72 | 22.78 | 48.33 | 85.76 |
| [Arun](arun/hull/withheld.json) | Opposing outlines | 7.78 | — | 23.24 | 23.39 | 48.59 | 85.81 |

The local and fine scores can improve together while particular regions regress. A missing P95 means at least the tail of the fixed reference is uncovered.

### Frontal features and opposing evidence

These fixed windows count every available source sample. The parent and new absolute fractions are percentages. Local and fine changes are in percentage points. A zero is a measured failure.
#### [Orla · saved](http://127.0.0.1:5202/?person=orla&target=saved&build=ten-hull&view=atlasFront)

| Camera | Region | Valid | Checked % | Opposing outlines % | Local Δ | Fine Δ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Front | bridge | 56,382 | 92.6 | 89.9 | -4.04 | +0.24 |
| Front | tip | 41,733 | 94.8 | 59.6 | -3.87 | +2.51 |
| Front | wings | 60,416 | 91.6 | 92.9 | +6.76 | +5.44 |
| Front | nostrils | 27,688 | 90.3 | 90.3 | +4.30 | +2.70 |
| Front | lidA | 48,206 | 93.3 | 94.9 | +1.06 | -0.40 |
| Front | lidB | 48,626 | 96.8 | 97.5 | +1.10 | +0.43 |
| Front | lips | 140,141 | 93.9 | 94.0 | +3.40 | +1.20 |
| Front | earA | 54,556 | 1.0 | 1.0 | +0.00 | +1.39 |
| Front | earB | 64,645 | 29.3 | 29.2 | +0.14 | +0.11 |
| Portrait | bridge | 37,253 | 91.5 | 60.9 | -0.89 | +0.61 |
| Portrait | tip | 27,554 | 47.3 | 20.3 | -4.34 | +0.33 |
| Portrait | wings | 39,916 | 70.1 | 71.9 | -1.90 | +3.77 |
| Portrait | nostrils | 18,282 | 68.1 | 68.2 | +1.27 | +1.14 |
| Portrait | lidA | 31,606 | 27.6 | 30.8 | +5.91 | +2.27 |
| Portrait | lidB | 31,806 | 62.1 | 67.6 | +2.28 | +1.77 |
| Portrait | lips | 91,988 | 86.1 | 83.7 | +0.05 | -0.15 |
| Portrait | earA | 33,663 | 0.0 | 0.1 | -0.88 | -0.12 |
| Portrait | earB | 37,254 | 0.4 | 0.2 | +1.24 | +0.47 |

#### [Orla · direct](http://127.0.0.1:5202/?person=orla&target=direct&build=direct-hull&view=front)

| Camera | Region | Valid | Checked % | Opposing outlines % | Local Δ | Fine Δ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Front | bridge | 57,273 | 100.0 | 100.0 | +7.29 | +0.78 |
| Front | tip | 42,541 | 81.5 | 82.5 | +5.70 | +2.27 |
| Front | wings | 61,614 | 86.3 | 91.1 | +16.08 | +6.20 |
| Front | nostrils | 28,300 | 65.5 | 68.7 | +11.90 | +3.75 |
| Front | lidA | 48,030 | 90.7 | 91.7 | +1.53 | +0.28 |
| Front | lidB | 47,654 | 79.5 | 81.2 | +2.51 | +0.22 |
| Front | lips | 142,674 | 84.0 | 85.4 | +6.71 | +1.51 |
| Front | earA | 56,176 | 14.4 | 13.9 | +0.10 | -0.72 |
| Front | earB | 64,524 | 46.4 | 48.4 | +0.19 | +0.24 |

#### [Arun · saved](http://127.0.0.1:5202/?person=arun&target=saved&build=ten-hull&view=atlasFront)

| Camera | Region | Valid | Checked % | Opposing outlines % | Local Δ | Fine Δ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Front | bridge | 42,642 | 44.8 | 43.9 | +0.55 | +0.72 |
| Front | tip | 32,378 | 24.3 | 29.3 | +5.46 | +1.69 |
| Front | wings | 44,491 | 44.1 | 53.1 | +2.83 | +3.78 |
| Front | nostrils | 19,657 | 51.6 | 59.6 | +3.33 | +5.68 |
| Front | lidA | 41,146 | 59.6 | 60.8 | +3.61 | +1.85 |
| Front | lidB | 38,996 | 56.2 | 58.9 | +4.12 | +2.20 |
| Front | lips | 91,196 | 65.6 | 70.7 | +2.41 | +0.21 |
| Front | earA | 46,898 | 7.3 | 9.6 | +15.47 | +7.39 |
| Front | earB | 49,325 | 28.4 | 31.2 | +11.79 | +6.16 |
| Portrait | bridge | 25,588 | 88.9 | 90.4 | +2.28 | +2.13 |
| Portrait | tip | 19,401 | 25.2 | 24.3 | +7.00 | +1.60 |
| Portrait | wings | 26,707 | 21.3 | 22.9 | +8.71 | +5.02 |
| Portrait | nostrils | 11,784 | 2.6 | 2.7 | +8.20 | +7.29 |
| Portrait | lidA | 24,475 | 76.7 | 80.4 | +3.17 | +2.82 |
| Portrait | lidB | 23,177 | 84.1 | 87.9 | +4.19 | +4.23 |
| Portrait | lips | 54,270 | 2.0 | 2.4 | +1.30 | +0.64 |
| Portrait | earA | 28,312 | 10.1 | 10.5 | +0.00 | +0.13 |
| Portrait | earB | 29,584 | 13.2 | 15.5 | +0.00 | +2.89 |

#### [Arun · direct](http://127.0.0.1:5202/?person=arun&target=direct&build=direct-hull&view=front)

| Camera | Region | Valid | Checked % | Opposing outlines % | Local Δ | Fine Δ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Front | bridge | 47,953 | 98.3 | 99.1 | -0.08 | +1.22 |
| Front | tip | 36,311 | 80.4 | 78.2 | -0.19 | +0.44 |
| Front | wings | 49,955 | 68.3 | 70.9 | +6.18 | +1.80 |
| Front | nostrils | 22,058 | 50.6 | 50.3 | +1.22 | +0.97 |
| Front | lidA | 46,593 | 66.9 | 69.9 | +4.83 | +1.58 |
| Front | lidB | 42,610 | 86.7 | 89.6 | +5.80 | +1.62 |
| Front | lips | 102,450 | 35.4 | 38.1 | +0.97 | +0.45 |
| Front | earA | 55,119 | 37.1 | 36.7 | +0.00 | -0.73 |
| Front | earB | 56,527 | 40.8 | 44.6 | +1.85 | +0.47 |

## Reading the result

The checked parent in the transfer tables is the original ten-view fit after fixing the eye inserts. The [change maps](transitions.md) isolate the final step from its immediate precursor, the coverage correction. The original, separately calibrated portrait is used for testing the replacement inputs. It is also part of the supplemented saved inputs. All real versions fail the independent camera tests.

[Fit log](checks/hull.txt) · [Peer groups](checks/hull-groups.txt) · [Rig and camera replay](checks/rendered.txt)
