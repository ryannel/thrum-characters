# Preserving coverage without restoring the whole neighbourhood

[Study](README.md) · [Every camera](retention.csv) · [All measured regions](retention-regions.csv) · [Correction](../../pipeline/depth/retention.py) · [Replay](reproduction.md)

The correction improves both relief tests on every main camera. Two of the 16 absolute depth scores decline. The real fits still fail the four independent gates. This is a separate study candidate. It leaves the original checked exports and the ordinary command unchanged.

## What restoring lost rays changes

On [Orla’s temple](directional.md), the checked export projects 2.389 mm above the chord. The depth and integrated normals put it within 0.16 mm of flat. The directional update lowers the projection, then the original coverage step undoes part of the change. It tapers the proposed motion around every restored triangle. A remote correction can suppress a useful update here.

![Same row in the colour reference, parent and two exported corrections](orla/retention.jpg)

Keep the earlier hits at float storage precision. Lock the three vertices of a supporting triangle wherever an earlier valid ray becomes empty. Solve for a smooth correction to the proposal using the energy of (M + s²L)ᵀ M⁻¹ (M + s²L), with lumped mass M, cotangent stiffness L and the original broad relief radius s = 6 mm. Add locks and render again until every old ray still hits. The constraints apply to coverage. Whether the right part of the surface is visible is a separate test.

The selected experiment also reserves one fine tolerance inside the absolute interval. A sample already within 2.896 mm gets a soft target at its old depth, pulled at most 0.482 mm towards the measurement if it would otherwise be near the limit. The source, valid mask and evaluation bounds stay fixed. This restraint on motion still has a cost on known data.

### Isolated trials on the saved Orla inputs

Heights and widths are model mm. The three intermediate heights precede any coverage restoration. “Taper” is the old directional export. “Restored” uses the new correction. “Initial loss” counts native rays that the proposal no longer hits. Every restored skin recovered all of them. The diagnostic changes below use the original eye inserts and are in percentage points relative to the checked ten-view fit. Only the selected method went through all export checks on all four sets.

| Trial | Before | Taper | Restored | Initial loss | Width | Front Δ | Left Δ | Back Δ | Right Δ | Portrait Δ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Early | 0.405 | — | 0.858 | 36,790 | 19.8 | -0.831 | -4.168 | -2.611 | -1.592 | -2.324 |
| Late | 1.719 → 1.325 → 1.089 | 1.727 | 1.282 | 28,628 | 20.0 | -1.191 | +0.177 | +1.292 | +1.949 | -0.742 |
| Guarded | 1.952 → 1.680 → 1.558 | 2.002 | 1.693 | 19,659 | 20.2 | -0.055 | -0.014 | +0.220 | +0.413 | -0.328 |
| Measured weights | 1.774 → 1.427 → 1.249 | — | 1.415 | 63,454 | 21.0 | -0.712 | -0.319 | -1.283 | +0.131 | -0.955 |
| Selected | 1.978 → 1.714 → 1.596 | — | 1.735 | 20,870 | 20.2 | +0.082 | +0.366 | +0.457 | +0.892 | -0.116 |
| Selected plus votes | 1.973 → 1.718 → 1.608 | — | 1.733 | 19,813 | 20.2 | +0.734 | +0.358 | +0.148 | +0.411 | -0.525 |

The early proposal reduces the ridge most and loses over four points on the left. Measured weights combine the source-derived normal length, pixel-scale silhouette pressure and lower restraint on mismatching normals. They widen the bridge. Adding native visibility votes to the selected trial helps the sheet front and worsens the close portrait. These trials informed selection on Orla. Both people had already been studied.

[Original pilot log](checks/retention-pilots.txt) · [Consolidated replay](checks/retention-probe.txt) · [Step data](orla/retention.json) · [Frozen settings](reserve-design.json)

## Can this prevent exact recovery?

Yes. Holding the starting shape as the permanent reference for the soft restraint biases a clean solution. The [controlled replay](reserve_control.py) uses the same 2,756 free MakeHuman sites, facet normals and [independently measured precision](control/free-precision.json) as the earlier tests. Four views enter the fit. The fifth is withheld. Each cell counts valid interior rays after GLB readback.

| View | Limit mm | Valid | At start | Fixed | Moving | Coverage only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| front | 0.0042961 | 121,618 | 5,526 | 5,985 | 121,618 | 121,618 |
| left | 0.0013550 | 142,228 | 1,784 | 2,090 | 142,228 | 142,228 |
| rear | 0.0019579 | 121,628 | 3,979 | 6,451 | 121,628 | 121,628 |
| right | 0.0009916 | 142,223 | 1,622 | 1,838 | 142,223 | 142,223 |
| held | 0.0009174 | 132,366 | 3,451 | 3,275 | 132,366 | 132,366 |

“Moving” updates the restraint from the current iterate at every step. “Coverage only” omits the restraint and keeps the directional inequalities. Both recover every ray, including the withheld view. Every method leaves a correct input unchanged. The final coverage correction moved no vertex on these clean problems. The [unit tests](checks/retention-tests.txt) separately exercise active restoration, a disconnected component and a change of world units. The photographic trial uses the fixed version and cannot claim this exact recovery.

[Fixed](control/reserve-fixed.json) · [Moving](control/reserve-moving.json) · [Coverage only](control/reserve-coverage.json) · [Actual outputs](checks/reserve-control.txt)

## Paired response to range alone

Repeat the [two edits](response.md) through the full correction. Each entry is the fitted gain in the camera used for measurement. Higher values below one mean less attenuation. The last two columns use the corrected fit and measure change outside the patches and how many previously common depth rays change visibility.

| Person | Input | View | Rise | Directional | Corrected | Recess | Directional | Corrected | Remote P95 mm | Hit changes |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Orla](orla/intervention/saved-reserve.json) | saved | portrait | 0.894 | 0.861 | 0.854 | 0.582 | 0.563 | 0.575 | 0.0137 | 0 |
| [Orla](orla/intervention/saved-reserve.json) | saved | sheet | 0.894 | 0.861 | 0.854 | 0.582 | 0.562 | 0.575 | 0.0116 | 0 |
| [Orla](orla/intervention/direct-reserve.json) | direct | sheet | 0.892 | 0.838 | 0.838 | 0.624 | 0.574 | 0.572 | 0.0033 | 0 |
| [Arun](arun/intervention/saved-reserve.json) | saved | portrait | 0.873 | 0.851 | 0.857 | 0.589 | 0.570 | 0.565 | 0.0090 | 0 |
| [Arun](arun/intervention/saved-reserve.json) | saved | sheet | 0.873 | 0.851 | 0.857 | 0.588 | 0.569 | 0.565 | 0.0089 | 0 |
| [Arun](arun/intervention/direct-reserve.json) | direct | sheet | 0.902 | 0.869 | 0.867 | 0.600 | 0.557 | 0.555 | 0.0062 | 0 |

[Edit log](checks/reserve-edits.txt) · [GLB validation](checks/glb-reserve.txt) · [Motion and coverage](checks/reserve.txt) · [Native support](checks/reserve-groups.txt)

## Transfer to the other inputs

The corrected pass improves depth on 14 of 16 main cameras, local relief on 16 and fine relief on 16. Across all 42 input cameras it gains 120,868 previously missing hits and loses none. Supported columns count only [uncontradicted pixels with independent support](peers.md). They never substitute for the results over all valid rays. Changes are in percentage points.

| Person | Sheet | View | Gained | Depth Δ | Local Δ | Fine Δ | Supported depth Δ | Local Δ | Fine Δ |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Orla | saved | Front | 3,690 | +0.082 | +0.805 | +0.425 | -0.072 | +0.693 | +0.279 |
| Orla | saved | Left | 688 | +0.366 | +0.761 | +0.405 | +0.327 | +0.787 | +0.252 |
| Orla | saved | Rear | 4,410 | +0.457 | +0.593 | +0.198 | +0.171 | +0.406 | +0.038 |
| Orla | saved | Right | 2,026 | +0.892 | +1.580 | +0.401 | +0.101 | +0.292 | +0.226 |
| Orla | direct | Front | 934 | +0.922 | +1.759 | +0.418 | +0.148 | +1.977 | +0.266 |
| Orla | direct | Left | 4,503 | -0.121 | +2.470 | +0.809 | +0.065 | +0.675 | +0.212 |
| Orla | direct | Rear | 1,475 | -0.133 | +0.636 | +0.135 | -0.095 | +0.634 | +0.047 |
| Orla | direct | Right | 5,003 | +0.219 | +4.259 | +1.037 | +0.027 | +0.244 | -0.012 |
| Arun | saved | Front | 4,794 | +1.079 | +2.388 | +0.571 | +1.327 | +2.659 | +0.270 |
| Arun | saved | Left | 3,601 | +0.360 | +1.722 | +0.644 | +1.130 | +0.090 | +0.627 |
| Arun | saved | Rear | 5,347 | +0.514 | +0.647 | +0.318 | -0.276 | -0.305 | +0.006 |
| Arun | saved | Right | 3,979 | +0.335 | +0.578 | +0.356 | +0.470 | +1.143 | +0.549 |
| Arun | direct | Front | 1,063 | +1.425 | +1.760 | +0.333 | +1.324 | +3.179 | +0.935 |
| Arun | direct | Left | 7,894 | +0.396 | +1.086 | +0.298 | +0.071 | +0.801 | +0.105 |
| Arun | direct | Rear | 1,139 | +0.566 | +0.648 | +0.343 | +0.486 | +0.330 | +0.158 |
| Arun | direct | Right | 1,748 | +0.278 | +1.384 | +0.254 | +0.054 | +0.933 | +0.169 |

The profile test uses the same fixed row definitions as the [coupled fit](profiles.md). Positive offsets mean the silhouette projects too far forward. All figures below are model mm.

| Person | Sheet | Evidence | Frontal width | Left offset | Right offset |
| --- | --- | --- | ---: | ---: | ---: |
| Orla | saved | [Score](orla/reserve/saved-scores.json) · [Rig](orla/reserve/saved.json) · [Profiles](orla/reserve/saved-outlines.json) · [Support](orla/reserve/saved-peer-scores.json) | 20.20 → 20.20 | 5.08 → 4.77 | 4.84 → 4.53 |
| Orla | direct | [Score](orla/reserve/direct-scores.json) · [Rig](orla/reserve/direct.json) · [Profiles](orla/reserve/direct-outlines.json) · [Support](orla/reserve/direct-peer-scores.json) | 18.80 → 18.80 | 0.92 → 0.92 | 0.51 → 0.61 |
| Arun | saved | [Score](arun/reserve/saved-scores.json) · [Rig](arun/reserve/saved.json) · [Profiles](arun/reserve/saved-outlines.json) · [Support](arun/reserve/saved-peer-scores.json) | 23.20 → 23.20 | 2.93 → 2.82 | 3.71 → 3.48 |
| Arun | direct | [Score](arun/reserve/direct-scores.json) · [Rig](arun/reserve/direct.json) · [Profiles](arun/reserve/direct-outlines.json) · [Support](arun/reserve/direct-peer-scores.json) | 22.40 → 22.20 | 3.79 → 3.68 | 5.35 → 5.35 |

### Close portrait held out from each replacement fit

Both fits use only the replacement sheet for ranges. These rows compare them with the same separately registered portrait depth, without adding it to the solve.

| Person | Version | Median mm | P95 mm | Depth % | Local % | Fine % | Coverage % |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Orla](orla/reserve/withheld.json) | Checked | 3.63 | 30.34 | 41.76 | 37.78 | 58.12 | 97.88 |
| [Orla](orla/reserve/withheld.json) | Corrected | 3.61 | 30.31 | 41.72 | 38.44 | 58.43 | 97.89 |
| [Arun](arun/reserve/withheld.json) | Checked | 7.91 | — | 22.72 | 22.78 | 48.33 | 85.76 |
| [Arun](arun/reserve/withheld.json) | Corrected | 7.79 | — | 22.92 | 23.26 | 48.60 | 85.82 |

The local and fine scores can improve together while particular regions regress. A missing P95 means at least the tail of the fixed reference is uncovered.

### Frontal features and opposing evidence

These fixed windows count every available source sample. The parent and new absolute fractions are percentages. Local and fine changes are in percentage points. A zero is a measured failure.
#### [Orla · saved](http://127.0.0.1:5202/?person=orla&target=saved&build=ten-reserve&view=atlasFront)

| Camera | Region | Valid | Checked % | Corrected % | Local Δ | Fine Δ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Front | bridge | 56,382 | 92.6 | 93.6 | +0.48 | +0.23 |
| Front | tip | 41,733 | 94.8 | 95.0 | +3.75 | +2.25 |
| Front | wings | 60,416 | 91.6 | 96.0 | +8.07 | +6.10 |
| Front | nostrils | 27,688 | 90.3 | 93.1 | +1.86 | +3.77 |
| Front | lidA | 48,206 | 93.3 | 94.9 | +1.01 | -0.39 |
| Front | lidB | 48,626 | 96.8 | 97.5 | +0.97 | +0.44 |
| Front | lips | 140,141 | 93.9 | 94.0 | +3.49 | +1.21 |
| Front | earA | 54,556 | 1.0 | 1.1 | +0.00 | +1.41 |
| Front | earB | 64,645 | 29.3 | 29.5 | +0.11 | +0.15 |
| Portrait | bridge | 37,253 | 91.5 | 91.5 | +3.16 | +1.08 |
| Portrait | tip | 27,554 | 47.3 | 45.9 | +1.79 | +1.48 |
| Portrait | wings | 39,916 | 70.1 | 72.5 | +0.33 | +4.59 |
| Portrait | nostrils | 18,282 | 68.1 | 69.3 | +0.10 | +2.53 |
| Portrait | lidA | 31,606 | 27.6 | 30.9 | +5.56 | +2.19 |
| Portrait | lidB | 31,806 | 62.1 | 67.7 | +2.30 | +1.72 |
| Portrait | lips | 91,988 | 86.1 | 83.6 | +0.30 | -0.16 |
| Portrait | earA | 33,663 | 0.0 | 0.0 | -0.83 | -0.04 |
| Portrait | earB | 37,254 | 0.4 | 0.2 | +1.20 | +0.33 |

#### [Orla · direct](http://127.0.0.1:5202/?person=orla&target=direct&build=direct-reserve&view=front)

| Camera | Region | Valid | Checked % | Corrected % | Local Δ | Fine Δ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Front | bridge | 57,273 | 100.0 | 100.0 | +7.23 | +0.78 |
| Front | tip | 42,541 | 81.5 | 82.5 | +5.75 | +2.24 |
| Front | wings | 61,614 | 86.3 | 91.0 | +16.05 | +6.16 |
| Front | nostrils | 28,300 | 65.5 | 68.5 | +11.87 | +3.65 |
| Front | lidA | 48,030 | 90.7 | 91.7 | +1.53 | +0.26 |
| Front | lidB | 47,654 | 79.5 | 81.2 | +2.53 | +0.22 |
| Front | lips | 142,674 | 84.0 | 85.4 | +6.72 | +1.51 |
| Front | earA | 56,176 | 14.4 | 14.0 | +0.08 | -0.68 |
| Front | earB | 64,524 | 46.4 | 48.7 | +0.29 | +0.21 |

#### [Arun · saved](http://127.0.0.1:5202/?person=arun&target=saved&build=ten-reserve&view=atlasFront)

| Camera | Region | Valid | Checked % | Corrected % | Local Δ | Fine Δ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Front | bridge | 42,642 | 44.8 | 44.5 | +0.76 | +0.70 |
| Front | tip | 32,378 | 24.3 | 29.5 | +5.44 | +1.67 |
| Front | wings | 44,491 | 44.1 | 53.3 | +2.81 | +3.78 |
| Front | nostrils | 19,657 | 51.6 | 59.6 | +3.32 | +5.67 |
| Front | lidA | 41,146 | 59.6 | 60.7 | +3.62 | +1.85 |
| Front | lidB | 38,996 | 56.2 | 58.9 | +4.12 | +2.20 |
| Front | lips | 91,196 | 65.6 | 70.7 | +2.41 | +0.21 |
| Front | earA | 46,898 | 7.3 | 9.8 | +15.41 | +7.43 |
| Front | earB | 49,325 | 28.4 | 31.6 | +12.00 | +6.08 |
| Portrait | bridge | 25,588 | 88.9 | 90.1 | +2.40 | +2.14 |
| Portrait | tip | 19,401 | 25.2 | 23.8 | +7.01 | +1.60 |
| Portrait | wings | 26,707 | 21.3 | 22.8 | +8.68 | +4.99 |
| Portrait | nostrils | 11,784 | 2.6 | 2.7 | +8.22 | +7.31 |
| Portrait | lidA | 24,475 | 76.7 | 80.4 | +3.18 | +2.81 |
| Portrait | lidB | 23,177 | 84.1 | 87.9 | +4.16 | +4.22 |
| Portrait | lips | 54,270 | 2.0 | 2.4 | +1.30 | +0.65 |
| Portrait | earA | 28,312 | 10.1 | 10.7 | +0.00 | +0.14 |
| Portrait | earB | 29,584 | 13.2 | 15.8 | +0.00 | +2.93 |

#### [Arun · direct](http://127.0.0.1:5202/?person=arun&target=direct&build=direct-reserve&view=front)

| Camera | Region | Valid | Checked % | Corrected % | Local Δ | Fine Δ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Front | bridge | 47,953 | 98.3 | 99.0 | +0.40 | +1.26 |
| Front | tip | 36,311 | 80.4 | 78.0 | -0.54 | +0.51 |
| Front | wings | 49,955 | 68.3 | 71.1 | +6.81 | +1.73 |
| Front | nostrils | 22,058 | 50.6 | 49.9 | +1.84 | +1.34 |
| Front | lidA | 46,593 | 66.9 | 69.9 | +4.98 | +1.62 |
| Front | lidB | 42,610 | 86.7 | 89.6 | +6.43 | +1.69 |
| Front | lips | 102,450 | 35.4 | 38.1 | +0.98 | +0.46 |
| Front | earA | 55,119 | 37.1 | 36.8 | +0.00 | -0.60 |
| Front | earB | 56,527 | 40.8 | 45.0 | +1.72 | +0.42 |

