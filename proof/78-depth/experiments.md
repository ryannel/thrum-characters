# Capture and fitting experiments

[Study](README.md) · [Orla](orla/README.md) · [Arun](arun/README.md) · [Reproduction](reproduction.md)

All tables use the original scoring domains and precision. No follow-up result selects a different reference for a candidate. Depth errors are absolute model mm. A missing P95 means more than 5% of the reference samples are missing at that quantile. Percentages retain missing samples as failures.

## What a repeat can rule out

Orla’s independent second depth measurement uses the identical submitted image and prompt. Neither the camera nor any source pixel is moved. The two positive affine calibrations are estimated separately on the same scaffold. If the measured values at a pixel differ by more than twice the frozen limit, no one rendered depth can pass both. This is a joint impossibility result. It does not say which observation is right.

![Two disjoint depth intervals at the same profile position](orla/intervals.jpg)

A stronger test keeps the first conversion fixed and lets each distinct palette value of the second output map to any one distance. For a group of pixels sharing a repeated code, the original values compatible with that distance must fit in an interval of width four tolerances. The number of pixels outside the most populated such interval is an unavoidable loss. Sum those losses across codes. This lower bound covers every global affine correction to the repeat. It assumes neither monotonicity nor a shape prior. No alternative conversion is used for scoring.

| Comparison | Common | Disjoint | % | Unavoidable | % |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Ordinary repeat](orla/repeat-intervals.json) | 31,230,017 | 3,245,815 | 10.39 | 976,976 | 3.13 |
| [Prompt change on the saved sheet](orla/same-intervals.json) | 31,173,381 | 3,286,752 | 10.54 | 321,318 | 1.03 |
| [Expanded repeat](orla/wide-repeat-intervals.json) | 31,214,932 | 5,178,504 | 16.59 | 2,359,829 | 7.56 |

The old-sheet row changes the depth wording as well as the random draw. The other two rows repeat an identical request. A number in [the region ledger](repeated-regions.csv) is an observation statistic on the common support of the two depth maps. The independent sculpt tests use each original valid domain.

## Could another affine depth scale rescue the silhouettes?

This [separate diagnostic](gauge.py) projects each measured ray through the two perpendicular main cameras. The pixel moves along an epipolar line as depth changes. In that line’s frame, take the earliest and latest possible overlap with the whole peer silhouette. Allow the intervening empty space too. Include two half pixel diagonals and an antialias pixel. Omit potential neck truncation at a touched frame border. The analysis assumes the complete target lies inside each tested peer strip. Label errors, pose drift or a different neck termination can break that assumption.

An empty intersection means the two silhouette intervals cannot accommodate that ray at any depth. Remove those rays for the isolated scale experiment. On the remainder solve the smallest possible worst excess over all non-negative slopes and free offsets. A maximum of three active input rays and their dual weights certify a positive bound. A zero result can include the degenerate flat map and is inconclusive. The last column repeats the test inside the depth tolerance’s physical inset and above the same 1.7-span calibration cut. It gives the largest possible slope relative to the original, given the frozen tolerance. No camera, score or mask changes in the main study.

| Person | Set | View | Rays | At crop | Empty | All mm | Inset mm | Upper mm | Max slope |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| orla | [saved](orla/saved-gauge.json) | Front | 2978448 | 0 | 1123 | 0.00 | 0.00 | 0.00 | 1.17 |
| orla | [saved](orla/saved-gauge.json) | Left | 3435471 | 0 | 18471 | 40.85 | 17.62 | 0.00 | 2.55 |
| orla | [saved](orla/saved-gauge.json) | Rear | 2912735 | 31810 | 15438 | 0.00 | 0.00 | 0.00 | 2.03 |
| orla | [saved](orla/saved-gauge.json) | Right | 3462035 | 0 | 15179 | 42.13 | 0.00 | 0.00 | 2.03 |
| orla | [direct](orla/direct-gauge.json) | Front | 3013137 | 8450 | 0 | 0.00 | 0.00 | 0.00 | 1.09 |
| orla | [direct](orla/direct-gauge.json) | Left | 3527864 | 0 | 6491 | 44.20 | 0.00 | 0.00 | 2.95 |
| orla | [direct](orla/direct-gauge.json) | Rear | 3008100 | 53115 | 5738 | 0.00 | 0.00 | 0.00 | 2.21 |
| orla | [direct](orla/direct-gauge.json) | Right | 3560736 | 0 | 0 | 25.92 | 0.00 | 0.00 | 2.38 |
| orla | [wide](orla/wide-gauge.json) | Front | 3012136 | 8450 | 0 | 0.00 | 0.00 | 0.00 | 0.87 |
| orla | [wide](orla/wide-gauge.json) | Left | 3526184 | 0 | 6488 | 44.20 | 0.00 | 0.00 | 1.86 |
| orla | [wide](orla/wide-gauge.json) | Rear | 3007192 | 53107 | 5738 | 0.00 | 0.00 | 0.00 | 1.32 |
| orla | [wide](orla/wide-gauge.json) | Right | 3559101 | 0 | 0 | 25.94 | 0.00 | 0.00 | 1.81 |
| arun | [saved](arun/saved-gauge.json) | Front | 2593197 | 7008 | 35238 | 4.88 | 3.59 | 0.00 | 1.33 |
| arun | [saved](arun/saved-gauge.json) | Left | 2833986 | 0 | 125104 | 3.10 | 0.00 | 0.00 | 3.73 |
| arun | [saved](arun/saved-gauge.json) | Rear | 2215658 | 0 | 0 | 0.00 | 0.00 | 0.00 | 2.62 |
| arun | [saved](arun/saved-gauge.json) | Right | 2887179 | 0 | 112069 | 13.00 | 4.27 | 0.00 | 2.38 |
| arun | [direct](arun/direct-gauge.json) | Front | 2884798 | 10186 | 39051 | 0.08 | 0.00 | 0.00 | 1.22 |
| arun | [direct](arun/direct-gauge.json) | Left | 3213035 | 0 | 133587 | 1.52 | 0.00 | 0.00 | 0.02 |
| arun | [direct](arun/direct-gauge.json) | Rear | 2504265 | 0 | 0 | 0.00 | 0.00 | 0.00 | 2.11 |
| arun | [direct](arun/direct-gauge.json) | Right | 3154349 | 0 | 108397 | 1.97 | 0.00 | 0.00 | 1.64 |
| arun | [wide](arun/wide-gauge.json) | Front | 2884288 | 10178 | 39031 | 0.07 | 0.00 | 0.00 | 1.31 |
| arun | [wide](arun/wide-gauge.json) | Left | 3212534 | 0 | 133545 | 1.58 | 0.00 | 0.00 | 1.87 |
| arun | [wide](arun/wide-gauge.json) | Rear | 2504106 | 0 | 0 | 0.00 | 0.00 | 0.00 | 1.97 |
| arun | [wide](arun/wide-gauge.json) | Right | 3154047 | 0 | 108274 | 1.95 | 0.00 | 0.00 | 1.42 |

The 17.62 mm inset bound on Orla’s saved left view uses a crown sample and a low neck sample with the same depth code. It disappears when the neck is withheld. The 3.85 mm gap on her profile bridge in the repeat image is a separate, fixed-camera inconsistency. [Clean control, bad label and three-ray example](control/gauge.json).

## Which improvements come from the normal prompt?

The first experiment changed the sheet and both maps together. The [paired follow-up](normal-protocol.md) held the colour and depth images, axes, cameras, signs, calibration scaffold and solver fixed. One earlier-prompt normal map per approved replacement sheet isolates the change after registration. Both plates passed the colour review. The experiment retains all eligible grid locations common to the two tests, including any unresolved in either one. A patch must pass forward and reverse correlation and a 2 px cycle check before its offset counts.

Within 1 and within 2 count measured offsets in native pixels. The three columns on the right are medians of cell statistics for normal silhouette IoU, symmetric rim P95 and normal error against the depth slope at 0.4 mm.

| Person | Pair | Prompt | Tested | Resolved | Within 1 | Within 2 | IoU % | Rim P95 | Slope ° |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [orla](orla/normal-control/paired.json) | RGB–N | earlier | 2040 | 514 | 457 | 490 | 99.83 | 1.41 | 19.62 |
| [orla](orla/normal-control/paired.json) | RGB–N | current | 2040 | 986 | 937 | 960 | 99.83 | 1.41 | 18.15 |
| [orla](orla/normal-control/paired.json) | Z–N | earlier | 2040 | 166 | 38 | 73 | 99.83 | 1.41 | 19.62 |
| [orla](orla/normal-control/paired.json) | Z–N | current | 2040 | 161 | 39 | 72 | 99.83 | 1.41 | 18.15 |
| [arun](arun/normal-control/paired.json) | RGB–N | earlier | 2284 | 1077 | 1043 | 1064 | 98.90 | 50.28 | 20.54 |
| [arun](arun/normal-control/paired.json) | RGB–N | current | 2284 | 1281 | 1189 | 1245 | 99.64 | 3.16 | 20.78 |
| [arun](arun/normal-control/paired.json) | Z–N | earlier | 2284 | 168 | 41 | 74 | 98.90 | 50.28 | 20.54 |
| [arun](arun/normal-control/paired.json) | Z–N | current | 2284 | 276 | 75 | 127 | 99.64 | 3.16 | 20.78 |

The revised prompt increases small-offset RGB–normal matches on both approved sheets. Range-to-normal evidence is mixed. A higher resolved count can also result from copying texture into the normal field. Read [the per-view counts](normal-pairs.csv) with the angle tests and inspect the shape separately.

These GLBs use their own normal observations in the fit. Scoring uses the same direct maps for both solutions. The final rows for each person use the separate source portrait depth and normals withheld from both range fits. Front landmarks and the jaw prior still come from the portrait. The common camera scaffold used the current normal map, a potential advantage for that variant.

| Person | Camera | Normal | Median | P95 | Depth % | Local % | Fine % | Hit % | Angle ° |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| orla | Front | [earlier](orla/normal-control/control-on-direct.json) | 1.11 | 17.55 | 69.35 | 42.14 | 52.59 | 99.10 | 10.02 |
| orla | Front | [current](orla/scores/direct/direct.json) | 1.10 | 17.47 | 69.35 | 42.21 | 52.67 | 99.14 | 9.97 |
| orla | Left | [earlier](orla/normal-control/control-on-direct.json) | 3.18 | 29.61 | 48.72 | 53.36 | 74.89 | 98.81 | 10.76 |
| orla | Left | [current](orla/scores/direct/direct.json) | 3.20 | 29.62 | 48.62 | 53.39 | 74.90 | 98.81 | 10.74 |
| orla | Rear | [earlier](orla/normal-control/control-on-direct.json) | 2.00 | 24.67 | 56.06 | 46.19 | 67.42 | 98.24 | 11.10 |
| orla | Rear | [current](orla/scores/direct/direct.json) | 1.99 | 24.72 | 56.17 | 46.36 | 67.48 | 98.29 | 11.06 |
| orla | Right | [earlier](orla/normal-control/control-on-direct.json) | 1.96 | 21.00 | 55.37 | 51.05 | 69.52 | 99.38 | 10.26 |
| orla | Right | [current](orla/scores/direct/direct.json) | 1.96 | 21.02 | 55.30 | 50.85 | 69.51 | 99.37 | 10.25 |
| orla | Portrait | [earlier](orla/normal-control/control-on-saved.json) | 3.65 | 30.61 | 41.65 | 37.70 | 58.05 | 97.83 | 12.31 |
| orla | Portrait | [current](orla/scores/saved/direct.json) | 3.63 | 30.34 | 41.73 | 37.76 | 58.13 | 97.88 | 12.26 |
| arun | Front | [earlier](arun/normal-control/control-on-direct.json) | 1.94 | — | 57.53 | 30.94 | 38.90 | 87.47 | 16.80 |
| arun | Front | [current](arun/scores/direct/direct.json) | 1.93 | — | 57.52 | 31.00 | 38.94 | 87.47 | 16.77 |
| arun | Left | [earlier](arun/normal-control/control-on-direct.json) | 3.77 | 35.92 | 45.33 | 55.10 | 70.64 | 96.05 | 13.96 |
| arun | Left | [current](arun/scores/direct/direct.json) | 3.77 | 35.89 | 45.34 | 55.08 | 70.66 | 96.06 | 13.90 |
| arun | Rear | [earlier](arun/normal-control/control-on-direct.json) | 0.81 | 14.68 | 78.95 | 56.38 | 61.13 | 99.71 | 13.53 |
| arun | Rear | [current](arun/scores/direct/direct.json) | 0.81 | 14.69 | 78.95 | 56.39 | 61.11 | 99.69 | 13.53 |
| arun | Right | [earlier](arun/normal-control/control-on-direct.json) | 2.45 | 25.71 | 53.16 | 49.67 | 57.29 | 97.14 | 12.88 |
| arun | Right | [current](arun/scores/direct/direct.json) | 2.46 | 25.73 | 53.09 | 49.69 | 57.29 | 97.14 | 12.87 |
| arun | Portrait | [earlier](arun/normal-control/control-on-saved.json) | 7.88 | — | 22.77 | 22.84 | 48.31 | 85.76 | 13.77 |
| arun | Portrait | [current](arun/scores/saved/direct.json) | 7.91 | — | 22.74 | 22.81 | 48.32 | 85.76 | 13.78 |

The current normal instructions stay in the ordinary command for their measurable interior alignment. These two pairs provide no basis for claiming that the generator has solved likeness or that correspondence on the face generalises to hidden anatomy.

## More levels in the depth image

The [expanded range test](range-protocol.md) keeps the submitted colour sheet, solver, normals, decoder and rigid cameras fixed. Only the depth request and its whole-view conversion change. The display scale expands around a yellow central plane to separate nearby surfaces. Each spacing is the pixel-weighted median of half the distance between a decoded level’s neighbours. A small step does not measure optical resolution. Slope is the median angle between supplied normals and the slopes of the depth field at 0.4 mm.

| Person | Range | Front mm | Left mm | Back mm | Right mm | Front ° | Left ° | Back ° | Right ° |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| orla | [direct](orla/direct-palette.json) | 0.677 | 0.472 | 0.528 | 0.543 | 15.3 | 21.0 | 17.8 | 18.5 |
| orla | [wide](orla/wide-palette.json) | 0.269 | 0.173 | 0.216 | 0.185 | 11.0 | 14.9 | 11.9 | 11.7 |
| arun | [direct](arun/direct-palette.json) | 0.830 | 0.495 | 0.709 | 0.735 | 20.7 | 23.8 | 19.4 | 20.8 |
| arun | [wide](arun/wide-palette.json) | 0.278 | 0.167 | 0.163 | 0.204 | 16.0 | 19.4 | 14.0 | 14.6 |

All eight main-camera step sizes and all eight slope discrepancies decrease. The repeat and cross-camera differences go in different directions. The original absolute, local and fine tolerances stay in force throughout. The alternative noise estimates are diagnostic only.

| Range | Repeat mm | Local | Fine | Cross mm | Local | Fine |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [ordinary](tolerances.json) | 1.410 | 0.515 | 0.389 | 5.271 | 0.389 | 0.234 |
| [expanded](range-noise.json) | 2.852 | 0.364 | 0.191 | 3.500 | 0.352 | 0.107 |

The two export pairs below are both scored on the same independent portrait camera. Neither fit used the depth or normal measurements of that portrait. Complete reciprocal tests are in the individual result tables.

| Person | Range | Median | P95 | Depth % | Local % | Fine % | Hit % | Angle ° |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| orla | direct | 3.63 | 30.34 | 41.73 | 37.76 | 58.13 | 97.88 | 12.26 |
| orla | wide | 3.53 | 30.41 | 42.51 | 41.39 | 57.94 | 97.77 | 11.60 |
| arun | direct | 7.91 | — | 22.74 | 22.81 | 48.32 | 85.76 | 13.78 |
| arun | wide | 7.36 | — | 21.76 | 25.80 | 48.72 | 85.78 | 14.57 |

The ordinary range remains the default. The expanded mode is available with `--expanded`. Its absolute repeatability is worse and the portrait gains do not transfer. The narrow ridge down the centre of Orla’s forehead is particularly clear in the expanded fit.

![Orla palette and regularisation follow-up](orla/palette.jpg)

![Arun palette follow-up](arun/palette.jpg)

### Why stronger normal constraints were left out

An additional Orla test derives the normal length in the moment equations from √2 times the single-map range scale divided by the tangent of the median angle between depth slopes and measured normals. The radius is 1.6 mm on the cage and 0.4 mm on the detail grid. This reduces the forehead ridge but sacrifices profile depth. A better-looking forehead alone cannot qualify a replacement. No variant in this table changes the regularisation of the primary comparison.

| Target | Slopes | Front | Left | Back | Right | Front L | Left L | Back L | Right L |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| saved | original | 73.30 | 52.74 | 61.53 | 61.54 | 41.32 | 53.07 | 45.66 | 49.36 |
| saved | [stronger](orla/strength/saved-scores.json) | 73.15 | 48.22 | 58.83 | 58.99 | 42.80 | 56.07 | 47.81 | 50.38 |
| wide | original | 74.78 | 53.23 | 60.49 | 63.32 | 49.97 | 54.33 | 49.98 | 53.14 |
| wide | [stronger](orla/strength/wide-scores.json) | 70.36 | 46.10 | 55.92 | 58.38 | 52.54 | 58.86 | 55.66 | 58.36 |

Checked exports are used for both stronger fits and the original saved fit. The original expanded row uses its pre-clearance export. The palette score comparisons above use the pre-clearance versions of both candidates.

## Regaining a projected surface

Visibility changes on every iteration. The fixed anatomical prior in the sealed solver has zero support outside the initial projected mesh. Some initially missing triangles grow into view. Their newly visible pixels can influence silhouette constraints but retain zero weight in the dense equations. Other zero weights correspond to real exclusions, such as the lower neck cut. All valid rays remain in the evaluation.

The columns count native pixels. No prior refers only to zero prior outside the starting projection. Recovered is its subset covered by the final checked GLB. Wrong counts recovered rays beyond the absolute tolerance. The last column counts all missing GLB hits regardless of prior.

| Person | Set | Valid | No prior | Recovered | Wrong | All missing |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| orla | [saved](orla/saved-frontier.json) | 33,045,602 | 639,983 | 102,816 | 83,874 | 824,352 |
| orla | [direct](orla/direct-frontier.json) | 31,232,042 | 365,709 | 50,142 | 43,704 | 695,833 |
| arun | [saved](arun/saved-frontier.json) | 27,923,550 | 2,022,373 | 95,991 | 89,775 | 2,111,605 |
| arun | [direct](arun/direct-frontier.json) | 28,515,539 | 1,586,879 | 116,830 | 108,462 | 1,654,379 |

The follow-up extends just the model prior from the nearest boundary before the fit. Depth, normal, mask, calibration, every existing weight on the model and all scoring rules remain identical. The projected pixels gain authority only after a triangle arrives. A [regression test](../../tests/test_depth_fusion.py) exercises a growing patch and a deliberate exclusion. The following differences in percentage points are between checked exports on the original saved data.

| Person | View | Restored grid sites | Δ hit | Δ depth | Δ local | Δ fine |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [orla](orla/continued/saved-scores.json) | Front | 1113 | 0.0058 | 0.0077 | -0.0171 | -0.0022 |
| [orla](orla/continued/saved-scores.json) | Left oblique | 1216 | 0.0016 | 0.0434 | 0.0167 | -0.0063 |
| [orla](orla/continued/saved-scores.json) | Left | 271 | 0.0001 | -0.0192 | 0.0127 | 0.0029 |
| [orla](orla/continued/saved-scores.json) | Left rear | 460 | 0.0001 | -0.0187 | -0.0039 | -0.0026 |
| [orla](orla/continued/saved-scores.json) | Rear | 529 | 0.0037 | -0.0037 | -0.0357 | -0.0018 |
| [orla](orla/continued/saved-scores.json) | Right rear | 936 | 0.0016 | -0.0053 | 0.0015 | 0.0004 |
| [orla](orla/continued/saved-scores.json) | Right | 106 | 0.0005 | 0.0161 | 0.0199 | 0.0022 |
| [orla](orla/continued/saved-scores.json) | Right oblique | 758 | 0.0031 | 0.0035 | 0.0145 | 0.0041 |
| [orla](orla/continued/saved-scores.json) | Crown | 239 | 0.0051 | 0.0087 | 0.0208 | 0.0045 |
| [orla](orla/continued/saved-scores.json) | Under jaw | 1370 | 0.0062 | 0.0312 | 0.0023 | -0.0030 |
| [orla](orla/continued/saved-scores.json) | Portrait | 685 | 0.0005 | 0.0101 | 0.0213 | 0.0081 |
| [arun](arun/continued/saved-scores.json) | Front | 279 | 0.0139 | 0.0035 | 0.2443 | 0.0689 |
| [arun](arun/continued/saved-scores.json) | Left oblique | 606 | 0.0030 | 0.0225 | 0.0165 | 0.0018 |
| [arun](arun/continued/saved-scores.json) | Left | 253 | -0.0100 | -0.0132 | -0.0945 | -0.0331 |
| [arun](arun/continued/saved-scores.json) | Left rear | 1645 | 0.0014 | -0.0040 | -0.0218 | 0.0116 |
| [arun](arun/continued/saved-scores.json) | Rear | 133 | 0.0150 | 0.0568 | 0.1433 | 0.1191 |
| [arun](arun/continued/saved-scores.json) | Right rear | 1225 | 0.0009 | 0.0362 | -0.0091 | -0.0015 |
| [arun](arun/continued/saved-scores.json) | Right | 252 | -0.0096 | -0.0134 | -0.0784 | -0.0237 |
| [arun](arun/continued/saved-scores.json) | Right oblique | 879 | 0.0021 | -0.0014 | 0.0065 | 0.0030 |
| [arun](arun/continued/saved-scores.json) | Crown | 640 | 0.0093 | 0.0044 | 0.0018 | 0.0025 |
| [arun](arun/continued/saved-scores.json) | Under jaw | 554 | 0.0123 | 0.0218 | 0.0006 | 0.0075 |
| [arun](arun/continued/saved-scores.json) | Portrait | 164 | 0.0166 | 0.0287 | -0.0001 | 0.0035 |

The changes have both signs. Restoring newly visible samples alone leaves large residuals and does not consistently improve the four main views. The original comparison retains the frozen prior.

## Correcting relief while preserving coverage

The [follow-up](bands-design.json) keeps the original scores and exports. The [range correction](../../pipeline/depth/bands.py) differentiates each filtered residual through its normalised Gaussian, including near irregular boundaries. Each contributing neighbour receives its share of the derivative. The three precisions set the relative weights. A separate normal term and the existing rig limits remain. Only the Orla saved case informed development. The [driver](refine.py) and settings were recorded before checking the other three cases.

Use the packed observations for five small steps. Then test every native camera after float32 rounding. If any formerly covered source sample no longer sees the skin, restore the supporting triangle from the parent and test again. Reject a step with unresolved losses. Verify the complete bust including eyes again after read-back. The counts cover all fitted cameras. Bridge and minimum gap are in model mm. Eye contacts count exterior triangles in the resting pose.

| Subject | Set | Bridge | Gained rays | Lost rays | Contacts before | After | Min gap |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [orla](orla/bands/ten-verified.json) | saved | 20.0 | 683 | 0 | 0 | 0 | 0.00792 |
| [orla](orla/bands/direct-verified.json) | direct | 19.0 | 629 | 0 | 0 | 0 | 0.01707 |
| [arun](arun/bands/ten-verified.json) | saved | 23.2 | 652 | 0 | 0 | 0 | 0.09371 |
| [arun](arun/bands/direct-verified.json) | direct | 22.2 | 1409 | 0 | 48 | 0 | 0.01312 |

The [first Arun replacement export](checks/bands-arun-direct.txt) failed exterior eye clearance. The [second check](bands_check.py) moves any penetrating insert back to the existing clearance surface, keeping every skin vertex and rig weight fixed. The two affected inserts receded by 0.077 and 0.085 mm. All four [verified files](checks/glb-bands.txt) passed five swept motion arcs. The viewer calls these candidates **Relief test**.

The changes below are in percentage points relative to each checked ten-view parent. The last two columns give the resulting absolute errors in mm.

| Subject | Set | Camera | Δ depth | Δ local | Δ fine | Median | P95 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [orla](orla/bands/ten-verified-scores.json) | saved | Front | 0.015 | 0.458 | 0.190 | 1.228 | 17.832 |
| [orla](orla/bands/ten-verified-scores.json) | saved | Left | 0.025 | 0.462 | 0.144 | 2.450 | 26.688 |
| [orla](orla/bands/ten-verified-scores.json) | saved | Rear | 0.020 | 0.243 | 0.044 | 1.544 | 22.478 |
| [orla](orla/bands/ten-verified-scores.json) | saved | Right | 0.029 | 0.503 | 0.125 | 1.464 | 17.008 |
| [orla](orla/bands/ten-verified-scores.json) | saved | Crown | -0.090 | 0.286 | 0.106 | 3.848 | 33.108 |
| [orla](orla/bands/ten-verified-scores.json) | saved | Under jaw | 0.086 | 0.205 | 0.043 | 3.966 | 44.441 |
| [orla](orla/bands/ten-verified-scores.json) | saved | Portrait | 0.067 | 0.559 | 0.236 | 1.907 | 22.921 |
| [orla](orla/bands/direct-verified-scores.json) | direct | Front | 0.167 | 0.871 | 0.333 | 1.093 | 17.478 |
| [orla](orla/bands/direct-verified-scores.json) | direct | Left | -0.072 | 0.392 | 0.137 | 3.211 | 29.633 |
| [orla](orla/bands/direct-verified-scores.json) | direct | Rear | -0.026 | 0.364 | 0.107 | 2.000 | 24.661 |
| [orla](orla/bands/direct-verified-scores.json) | direct | Right | -0.062 | 0.494 | 0.159 | 1.984 | 21.038 |
| [orla](orla/bands/direct-verified-scores.json) | direct | Crown | -0.031 | 0.068 | 0.003 | 6.160 | 31.611 |
| [orla](orla/bands/direct-verified-scores.json) | direct | Under jaw | -0.110 | 0.235 | 0.102 | 9.071 | 120.025 |
| [arun](arun/bands/ten-verified-scores.json) | saved | Front | 0.062 | 0.531 | 0.255 | 2.535 | — |
| [arun](arun/bands/ten-verified-scores.json) | saved | Left | -0.053 | 0.281 | 0.112 | 6.191 | 44.154 |
| [arun](arun/bands/ten-verified-scores.json) | saved | Rear | -0.021 | 0.289 | 0.164 | 0.713 | 16.246 |
| [arun](arun/bands/ten-verified-scores.json) | saved | Right | -0.084 | 0.293 | 0.081 | 4.681 | 36.944 |
| [arun](arun/bands/ten-verified-scores.json) | saved | Crown | 0.006 | 0.268 | 0.136 | 4.700 | — |
| [arun](arun/bands/ten-verified-scores.json) | saved | Under jaw | 0.099 | 0.258 | 0.164 | 5.207 | — |
| [arun](arun/bands/ten-verified-scores.json) | saved | Portrait | 0.061 | 0.480 | 0.276 | 6.930 | — |
| [arun](arun/bands/direct-verified-scores.json) | direct | Front | 0.234 | 0.869 | 0.367 | 1.900 | — |
| [arun](arun/bands/direct-verified-scores.json) | direct | Left | -0.101 | 0.315 | 0.057 | 3.779 | 35.898 |
| [arun](arun/bands/direct-verified-scores.json) | direct | Rear | 0.033 | 0.261 | 0.106 | 0.810 | 14.550 |
| [arun](arun/bands/direct-verified-scores.json) | direct | Right | 0.000 | 0.394 | 0.108 | 2.467 | 25.702 |
| [arun](arun/bands/direct-verified-scores.json) | direct | Crown | -0.009 | 0.000 | 0.032 | 6.306 | 30.191 |
| [arun](arun/bands/direct-verified-scores.json) | direct | Under jaw | 0.047 | 0.114 | 0.016 | 15.049 | 156.806 |

Local and fine agreement increased in all 16 main comparisons. The smallest local gain was 0.243 points and the largest was 0.871. Absolute agreement regressed in 7 of 16, by up to 0.101 points. The clay differences are small. This remains an experiment. The ordinary command keeps the original checked solution.

