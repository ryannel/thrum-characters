# 78 · When two smooth observations make a crease

[Study](README.md) · [Per-view measurements](directional.csv) · [Regions](directional-regions.csv) · [Procedure](reproduction.md)

The right side of Orla’s checked clay has a pronounced ridge above the ear. At native row 906 the measured depths at columns 1052, 1110 and 1168 put the middle pixel 0.14 mm behind a line between the ends. Integrating the measured normals through those pixels and the two midpoints puts it 0.16 mm in front. The checked mesh projects 2.39 mm in front. This [specific row](orla/ridge.json) was chosen after inspection to explain the failure. No coordinates or feature labels enter the fit.

![Orla, native ridge samples and angular changes](orla/ridge.jpg)

At that exported centre point the right depth asks for 6.55 mm less projection. The two right obliques ask for 2.69 and 3.63 mm more along their own axes. The point projects only 0.38 mm inside the close frontal outline along the row. These demands use different directions. Their values cannot be added as displacements. The original fit pulls the sides inward while trying to preserve a narrow extremum for other cameras. Across the plotted strip this reduces median range error and increases maximum normal error.

## Three trials on the same Orla pixels

The [new term](../../pipeline/depth/chords.py) compares a rendered chord height to the interval between two measured estimates. It leaves values inside the interval unchanged. The first estimate comes from three depths, the second from Simpson integration of the tangent slopes at five pixels. It tests horizontal, vertical and both diagonal directions near radii of 6 and 1.5 mm. Gaps and visible inserts interrupt the sample. Grazing angles, sudden first-hit changes and disagreement between the two fields reduce the weight. A second term in the guarded trial gives existing inliers less freedom to move near the edge of their depth tolerance. That restraint is soft. A separate re-render enforces zero lost coverage on the later trials.

These are [additional experiments](chords-design.json) after the original evaluation. Both identities were already familiar. Only Orla’s saved sheet was used for development. The early trial alters the cage and detail stages. The late trial adds the term to the [coupled fit](profiles.md). The guarded trial also restrains prior inliers. Only the last variant was transferred. All use the original fixed rays and precision.

| Version | Centre projection mm | Peak normal error ° | Strip median depth error mm |
| --- | ---: | ---: | ---: |
| Study 75 | 0.36 | 9.88 | 5.49 |
| Depth disabled | 0.24 | 11.30 | 7.07 |
| Ten views | 2.39 | 37.31 | 2.54 |
| Early correction | 0.40 | 21.06 | 5.24 |
| Late correction | 1.73 | 29.68 | 3.69 |
| Guarded correction | 2.00 | 35.55 | 3.17 |

The next table compares each trial with the checked ten-view model. Losses and gains cover all eleven cameras. Deltas are percentage points within the fixed absolute limit.

| Trial | Width mm | Lost | Gained | Front Δ | Left Δ | Rear Δ | Right Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Early correction](orla/chords/cage-scores.json) | 19.8 | 36,790 | 30,860 | -0.269 | -4.936 | -2.713 | -2.319 |
| [Late correction](orla/chords/coupled-scores.json) | 20.0 | 0 | 39,139 | -0.904 | 0.190 | 1.763 | 2.049 |
| [Guarded correction](orla/chords/saved-scores.json) | 20.2 | 0 | 22,779 | 0.062 | 0.018 | 0.514 | 0.517 |

The early fit comes closest to the measured bend here. It loses previously covered rays and profile depth agreement. The guarded version retains every prior ray, but the ridge remains distinct. A whole-view improvement therefore cannot establish local accuracy.

[Pilot replays](checks/chords-pilots.txt) · [Guarded replay](checks/chords-orla.txt) · [Five-pixel check](checks/ridge.txt) · [Transfer](checks/chords-transfer.txt)

## Transfer to the other inputs

The guarded pass improves depth on 13 of 16 main cameras, local relief on 16 and fine relief on 16. Across all 42 input cameras it gains 112,860 previously missing hits and loses none. Supported columns count only [uncontradicted pixels with independent support](peers.md). They never substitute for the results over all valid rays. Changes are in percentage points.

| Person | Sheet | View | Gained | Depth Δ | Local Δ | Fine Δ | Supported depth Δ | Local Δ | Fine Δ |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Orla | saved | Front | 3,324 | +0.062 | +0.798 | +0.366 | -0.019 | +0.626 | +0.252 |
| Orla | saved | Left | 882 | +0.018 | +0.829 | +0.336 | +0.312 | +0.628 | +0.167 |
| Orla | saved | Rear | 4,190 | +0.514 | +0.467 | +0.134 | +0.115 | +0.354 | +0.022 |
| Orla | saved | Right | 1,448 | +0.517 | +1.308 | +0.341 | +0.092 | +0.231 | +0.234 |
| Orla | direct | Front | 1,648 | +0.844 | +1.563 | +0.335 | +0.223 | +1.684 | +0.301 |
| Orla | direct | Left | 4,106 | -0.174 | +2.260 | +0.738 | +0.055 | +0.419 | +0.115 |
| Orla | direct | Rear | 1,862 | -0.200 | +0.593 | +0.099 | -0.059 | +0.569 | +0.031 |
| Orla | direct | Right | 5,539 | +0.009 | +3.530 | +0.891 | -0.007 | +0.146 | -0.008 |
| Arun | saved | Front | 5,057 | +0.919 | +2.180 | +0.555 | +1.178 | +2.327 | +0.284 |
| Arun | saved | Left | 3,736 | -0.151 | +1.849 | +0.631 | +0.471 | +0.430 | +0.529 |
| Arun | saved | Rear | 5,428 | +0.247 | +0.467 | +0.325 | -0.394 | -0.266 | +0.038 |
| Arun | saved | Right | 4,198 | +0.026 | +0.830 | +0.321 | +0.532 | +1.720 | +0.497 |
| Arun | direct | Front | 1,355 | +1.196 | +1.669 | +0.349 | +1.186 | +3.295 | +0.979 |
| Arun | direct | Left | 7,397 | +0.056 | +1.096 | +0.270 | +0.025 | +0.525 | +0.058 |
| Arun | direct | Rear | 1,578 | +0.322 | +0.701 | +0.325 | +0.287 | +0.291 | +0.160 |
| Arun | direct | Right | 1,752 | +0.133 | +1.379 | +0.207 | +0.051 | +0.913 | +0.102 |

The profile test uses the same fixed row definitions as the [coupled fit](profiles.md). Positive offsets mean the silhouette projects too far forward. All figures below are model mm.

| Person | Sheet | Evidence | Frontal width | Left offset | Right offset |
| --- | --- | --- | ---: | ---: | ---: |
| Orla | saved | [Score](orla/chords/saved-scores.json) · [Rig](orla/chords/saved.json) · [Profiles](orla/chords/saved-outlines.json) · [Support](orla/chords/saved-peer-scores.json) | 20.20 → 20.20 | 5.08 → 4.67 | 4.84 → 4.43 |
| Orla | direct | [Score](orla/chords/direct-scores.json) · [Rig](orla/chords/direct.json) · [Profiles](orla/chords/direct-outlines.json) · [Support](orla/chords/direct-peer-scores.json) | 18.80 → 18.80 | 0.92 → 0.92 | 0.51 → 0.51 |
| Arun | saved | [Score](arun/chords/saved-scores.json) · [Rig](arun/chords/saved.json) · [Profiles](arun/chords/saved-outlines.json) · [Support](arun/chords/saved-peer-scores.json) | 23.20 → 23.20 | 2.93 → 2.82 | 3.71 → 3.36 |
| Arun | direct | [Score](arun/chords/direct-scores.json) · [Rig](arun/chords/direct.json) · [Profiles](arun/chords/direct-outlines.json) · [Support](arun/chords/direct-peer-scores.json) | 22.40 → 22.20 | 3.79 → 3.34 | 5.35 → 4.90 |

### Close portrait held out from each replacement fit

Both fits use only the replacement sheet for ranges. These rows compare them with the same separately registered portrait depth, without adding it to the solve.

| Person | Version | Median mm | P95 mm | Depth % | Local % | Fine % | Coverage % |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Orla](orla/chords/withheld.json) | Checked | 3.63 | 30.34 | 41.76 | 37.78 | 58.12 | 97.88 |
| [Orla](orla/chords/withheld.json) | Guarded | 3.61 | 30.36 | 41.82 | 38.53 | 58.41 | 97.91 |
| [Arun](arun/chords/withheld.json) | Checked | 7.91 | — | 22.72 | 22.78 | 48.33 | 85.76 |
| [Arun](arun/chords/withheld.json) | Guarded | 7.77 | — | 23.07 | 23.41 | 48.70 | 85.82 |

The local and fine scores can improve together while particular regions regress. A missing P95 means at least the tail of the fixed reference is uncovered.

### Frontal features and opposing evidence

These fixed windows count every available source sample. The parent and new absolute fractions are percentages. Local and fine changes are in percentage points. A zero is a measured failure.
#### [Orla · saved](http://127.0.0.1:5202/?person=orla&target=saved&build=ten-chords&view=atlasFront)

| Camera | Region | Valid | Checked % | Guarded % | Local Δ | Fine Δ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Front | bridge | 56,382 | 92.6 | 93.2 | +0.05 | +0.23 |
| Front | tip | 41,733 | 94.8 | 94.6 | +3.58 | +2.00 |
| Front | wings | 60,416 | 91.6 | 95.8 | +7.81 | +5.69 |
| Front | nostrils | 27,688 | 90.3 | 92.8 | +2.50 | +3.29 |
| Front | lidA | 48,206 | 93.3 | 94.8 | +1.10 | -0.24 |
| Front | lidB | 48,626 | 96.8 | 97.2 | +1.48 | +0.42 |
| Front | lips | 140,141 | 93.9 | 94.6 | +3.03 | +0.89 |
| Front | earA | 54,556 | 1.0 | 0.9 | +0.00 | +1.01 |
| Front | earB | 64,645 | 29.3 | 27.9 | +0.22 | +0.05 |
| Portrait | bridge | 37,253 | 91.5 | 90.6 | +2.19 | +0.87 |
| Portrait | tip | 27,554 | 47.3 | 44.8 | +1.18 | +1.29 |
| Portrait | wings | 39,916 | 70.1 | 72.7 | +0.23 | +4.47 |
| Portrait | nostrils | 18,282 | 68.1 | 69.1 | +0.03 | +2.16 |
| Portrait | lidA | 31,606 | 27.6 | 30.3 | +4.93 | +2.06 |
| Portrait | lidB | 31,806 | 62.1 | 65.8 | +1.70 | +1.24 |
| Portrait | lips | 91,988 | 86.1 | 86.2 | +0.79 | -0.33 |
| Portrait | earA | 33,663 | 0.0 | 0.1 | -0.40 | +0.61 |
| Portrait | earB | 37,254 | 0.4 | 0.2 | +0.82 | +1.16 |

#### [Orla · direct](http://127.0.0.1:5202/?person=orla&target=direct&build=direct-chords&view=front)

| Camera | Region | Valid | Checked % | Guarded % | Local Δ | Fine Δ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Front | bridge | 57,273 | 100.0 | 100.0 | +7.13 | +0.82 |
| Front | tip | 42,541 | 81.5 | 82.3 | +5.43 | +2.16 |
| Front | wings | 61,614 | 86.3 | 91.7 | +14.79 | +5.73 |
| Front | nostrils | 28,300 | 65.5 | 71.1 | +11.64 | +3.51 |
| Front | lidA | 48,030 | 90.7 | 91.6 | +1.28 | +0.25 |
| Front | lidB | 47,654 | 79.5 | 81.0 | +2.40 | +0.25 |
| Front | lips | 142,674 | 84.0 | 85.5 | +5.23 | +1.13 |
| Front | earA | 56,176 | 14.4 | 13.6 | +0.12 | -0.68 |
| Front | earB | 64,524 | 46.4 | 47.6 | +0.18 | +0.53 |

#### [Arun · saved](http://127.0.0.1:5202/?person=arun&target=saved&build=ten-chords&view=atlasFront)

| Camera | Region | Valid | Checked % | Guarded % | Local Δ | Fine Δ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Front | bridge | 42,642 | 44.8 | 43.3 | +0.35 | +0.72 |
| Front | tip | 32,378 | 24.3 | 27.0 | +5.80 | +1.64 |
| Front | wings | 44,491 | 44.1 | 49.9 | +2.07 | +3.59 |
| Front | nostrils | 19,657 | 51.6 | 56.9 | +2.63 | +5.47 |
| Front | lidA | 41,146 | 59.6 | 60.4 | +2.71 | +1.68 |
| Front | lidB | 38,996 | 56.2 | 59.0 | +4.45 | +1.79 |
| Front | lips | 91,196 | 65.6 | 70.4 | +2.28 | +0.21 |
| Front | earA | 46,898 | 7.3 | 9.3 | +16.26 | +7.32 |
| Front | earB | 49,325 | 28.4 | 30.3 | +8.48 | +4.98 |
| Portrait | bridge | 25,588 | 88.9 | 90.0 | +2.80 | +2.10 |
| Portrait | tip | 19,401 | 25.2 | 23.1 | +8.88 | +1.55 |
| Portrait | wings | 26,707 | 21.3 | 22.6 | +8.85 | +4.90 |
| Portrait | nostrils | 11,784 | 2.6 | 2.4 | +8.04 | +7.02 |
| Portrait | lidA | 24,475 | 76.7 | 79.3 | +2.38 | +2.48 |
| Portrait | lidB | 23,177 | 84.1 | 86.6 | +2.34 | +3.11 |
| Portrait | lips | 54,270 | 2.0 | 2.3 | +1.06 | +0.60 |
| Portrait | earA | 28,312 | 10.1 | 10.1 | +0.00 | +0.77 |
| Portrait | earB | 29,584 | 13.2 | 14.4 | +0.00 | +2.63 |

#### [Arun · direct](http://127.0.0.1:5202/?person=arun&target=direct&build=direct-chords&view=front)

| Camera | Region | Valid | Checked % | Guarded % | Local Δ | Fine Δ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Front | bridge | 47,953 | 98.3 | 98.8 | +0.19 | +1.48 |
| Front | tip | 36,311 | 80.4 | 80.8 | +0.69 | +0.40 |
| Front | wings | 49,955 | 68.3 | 72.8 | +6.14 | +1.58 |
| Front | nostrils | 22,058 | 50.6 | 54.2 | +3.17 | +1.20 |
| Front | lidA | 46,593 | 66.9 | 69.3 | +4.33 | +1.79 |
| Front | lidB | 42,610 | 86.7 | 88.6 | +4.24 | +1.65 |
| Front | lips | 102,450 | 35.4 | 37.9 | +0.51 | +0.35 |
| Front | earA | 55,119 | 37.1 | 37.0 | +0.00 | -0.47 |
| Front | earB | 56,527 | 40.8 | 42.1 | +1.59 | +0.22 |

## Known geometry

The [clean test](chord_control.py) renders matching range and facet normals on the original 2,756-site MakeHuman problem. Only the four main cameras enter the solve. It adds the directional inequalities to the bounded coupled controller. There is no earlier photographic fit to retain. The correct shape generates no corrective rows and moves by zero. A different starting shape gives the following results after GLB export. The previous numerical tolerances are unchanged.

| Camera | Valid | Agreeing | Worst mm | Limit mm |
| --- | ---: | ---: | ---: | ---: |
| front | 121,618 | 121,618 | 0.00086975 | 0.00429605 |
| left | 142,228 | 142,228 | 0.00049019 | 0.00135495 |
| rear | 121,628 | 121,628 | 0.00021458 | 0.00195789 |
| right | 142,223 | 142,223 | 0.00037003 | 0.00099157 |
| held | 132,366 | 132,366 | 0.00027466 | 0.00091743 |

[Run log](checks/chords-control.txt) · [Full data](control/chords.json) · [Regression tests](checks/chord-tests.txt)

The unit tests also cover both sides of the interval, an incorrect normal on correct depth, missing measurements, occluders, changes of units and tangent integration. At a shared triangle edge, float rounding can select either normal. The synthetic incident weights changed by 0.05% between metres and millimetres with rays on edges. Each selected derivative still recovers the predicted displacement. A separate test with the rays off shared edges checks that the normalised energy is scale invariant.

