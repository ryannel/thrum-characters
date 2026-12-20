# How strongly does the measured section respond?

[Study](README.md) · [Initial update](stages.md) · [Test design](stage-protocol.md) · [Every step](section-response.csv) · [Replay](reproduction.md)

Change the depth under the two flanks of the original ruler in opposite directions on separate runs. Use the same two frontal fields on both people. Leave all other depths, normals and colour observations unchanged. This tests how much the frontal signals can move a constrained surface. A response of one is possible for an unconstrained copy. It would also ignore conflicting information from other directions.

![Original relief and response against the intended change](section-change.jpg)

The two bumps have σ = 3 mm and peak displacement ±2.896 mm per experiment. Their centres are 10.5 mm either side of the midpoint of the ±21 mm chord. They are added to the decoded depths in memory on the original packed and native grids. The solver receives no new geometry, landmarks or named regions. The previous solver still performs its own internal re-estimation.

## What emerges from the exported GLBs

For each of 209 columns, average the same ten 0.2 mm rows. Take half the difference between raised and recessed runs. Project this change onto the requested displacement with no intercept. Gain is the resulting coefficient. RMS gives the root mean square error against the requested displacement. Even RMS measures the shift of the average of both runs from the unmodified baseline. A linear response would give zero even RMS. Width uses the original half-height above a smoothed chord. Distances are model mm. Every pair uses the unadjusted GLB before the separate insert correction.
### Orla

| Evidence or fit | Recessed | Original | Raised | Width swing | Gain | RMS | Even RMS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Portrait depth](orla/section-response/inputs.json) | 17.2 | 19.4 | 22.4 | 5.2 | 0.9998 | 0.0004 | 0.0000 |
| [Sheet depth](orla/section-response/inputs.json) | 16.4 | 18.2 | 21.0 | 4.6 | 0.9998 | 0.0003 | 0.0000 |
| [Study 75](orla/section-response/legacy.json) | 23.2 | 23.2 | 23.2 | 0.0 | 0.0145 | 1.4130 | 0.0125 |
| [75 off](orla/section-response/disabled.json) | 22.0 | 22.0 | 22.0 | 0.0 | 0.0000 | 1.4338 | 0.0000 |
| [New off](orla/section-response/off.json) | 20.4 | 20.4 | 20.4 | 0.0 | 0.0000 | 1.4338 | 0.0000 |
| [Four](orla/section-response/four.json) | 18.8 | 20.0 | 21.2 | 2.4 | 0.5103 | 0.7143 | 0.0170 |
| [Ten](orla/section-response/ten.json) | 19.2 | 20.2 | 21.2 | 2.0 | 0.4288 | 0.8300 | 0.0388 |

### Arun

| Evidence or fit | Recessed | Original | Raised | Width swing | Gain | RMS | Even RMS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Portrait depth](arun/section-response/inputs.json) | 18.8 | 21.2 | 23.8 | 5.0 | 0.9997 | 0.0005 | 0.0000 |
| [Sheet depth](arun/section-response/inputs.json) | 19.8 | 22.2 | 24.0 | 4.2 | 0.9998 | 0.0003 | 0.0000 |
| [Study 75](arun/section-response/legacy.json) | 23.4 | 23.6 | 23.6 | 0.2 | 0.0152 | 1.4120 | 0.1464 |
| [75 off](arun/section-response/disabled.json) | 24.4 | 24.4 | 24.4 | 0.0 | 0.0000 | 1.4338 | 0.0000 |
| [New off](arun/section-response/off.json) | 24.4 | 24.4 | 24.4 | 0.0 | 0.0000 | 1.4338 | 0.0000 |
| [Four](arun/section-response/four.json) | 22.8 | 23.8 | 24.6 | 1.8 | 0.3863 | 0.9036 | 0.0289 |
| [Ten](arun/section-response/ten.json) | 22.4 | 23.2 | 24.0 | 1.6 | 0.3187 | 0.9969 | 0.0208 |

Orla moves from 0.015 in study 75 to 0.510 with four directions and 0.429 with ten. Arun moves from 0.015 in study 75 to 0.386 with four directions and 0.319 with ten. Both depth-disabled methods produced byte-identical GLBs for the two edits and the unmodified inputs. The two measured fronts have different starting profiles and are sampled at different scales. This is why their width changes differ for almost identical depth gains.

![Original portrait and signed ten-view outputs after insert clearance](section-clay.jpg)

### Does seating the eyes change the answer?

The [raw plate](section-raw.jpg) shows part of an insert through the skin below Arun’s lower lid. The plate above uses the separate [clearance procedure](inserts.py) on the baseline and both edited exports. Each corrected rig passes the 11 sampled poses and five swept arcs. The last column gives the largest change across all 209 averaged column depths, checking the original and both signs.

| Person | Views | Original gain | Checked gain | Max change mm |
| --- | --- | ---: | ---: | ---: |
| Orla | [Four](orla/section-response/four-checked.json) | 0.51033 | 0.51033 | 0.000000 |
| Orla | [Ten](orla/section-response/ten-checked.json) | 0.42879 | 0.42879 | 0.000000 |
| Arun | [Four](arun/section-response/four-checked.json) | 0.38631 | 0.38631 | 0.000000 |
| Arun | [Ten](arun/section-response/ten-checked.json) | 0.31873 | 0.31873 | 0.000000 |

[Clearance and motion log](checks/section-clearance.txt)

## Which stage responds?

The table shows how much of the signed input is present at the end of each update. Study 75 uses the XY landmark fit, final volume iteration, margin cage and final projection for the first four columns. The new fits use the frontal update, joint cage, subdivided skin and fine surface. The [long table](section-response.csv) identifies all actual phases, including aperture and profile steps for the earlier solver.

| Person | Method | First | Joint | Before detail | After detail | Read back |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Orla | Study 75 | 0.0000 | 0.0179 | 0.0199 | 0.0145 | 0.0145 |
| Orla | 75 off | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Orla | New off | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Orla | Four | 0.1814 | 0.3347 | 0.3309 | 0.5103 | 0.5103 |
| Orla | Ten | 0.1814 | 0.2828 | 0.2795 | 0.4288 | 0.4288 |
| Arun | Study 75 | 0.0000 | 0.0233 | 0.0232 | 0.0152 | 0.0152 |
| Arun | 75 off | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Arun | New off | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Arun | Four | 0.1490 | 0.2560 | 0.2535 | 0.3863 | 0.3863 |
| Arun | Ten | 0.1490 | 0.2189 | 0.2167 | 0.3187 | 0.3187 |

The [first update analysis](sensitivity.md) separates the effect of residual weighting from the effect of surface constraints and the available control points.

## How much height is changing?

Height above the chord in model mm and integrated area in square mm. Each group is ordered recessed, original and raised. A change to the flanks mainly alters the area. A change in the centre or either end of the measured chord can also change the height.

| Person | Source | Height − | Height | Height + | Area − | Area | Area + |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Orla | Portrait depth | 25.500 | 25.505 | 25.511 | 478.4 | 520.6 | 562.8 |
| Orla | Sheet depth | 23.260 | 23.274 | 23.292 | 409.8 | 452.0 | 494.2 |
| Orla | Study 75 | 19.247 | 19.262 | 19.290 | 442.6 | 443.5 | 444.4 |
| Orla | 75 off | 20.647 | 20.647 | 20.647 | 454.6 | 454.6 | 454.6 |
| Orla | New off | 20.997 | 20.997 | 20.997 | 447.7 | 447.7 | 447.7 |
| Orla | Four | 23.500 | 23.570 | 23.662 | 465.0 | 486.3 | 508.6 |
| Orla | Ten | 23.361 | 23.415 | 23.479 | 472.2 | 489.8 | 508.7 |
| Arun | Portrait depth | 21.199 | 21.203 | 21.207 | 427.4 | 469.6 | 511.8 |
| Arun | Sheet depth | 29.612 | 29.617 | 29.623 | 623.5 | 665.7 | 707.9 |
| Arun | Study 75 | 23.421 | 23.611 | 23.458 | 543.9 | 548.6 | 545.7 |
| Arun | 75 off | 19.280 | 19.280 | 19.280 | 462.0 | 462.0 | 462.0 |
| Arun | New off | 21.082 | 21.082 | 21.082 | 508.8 | 508.8 | 508.8 |
| Arun | Four | 22.223 | 22.295 | 22.398 | 511.6 | 528.0 | 546.0 |
| Arun | Ten | 23.024 | 23.136 | 23.265 | 525.6 | 540.4 | 555.2 |

These are deliberately inconsistent edits. Compare the [forehead intervention](response.md), which uses a single perturbed reference surface to change all viewing directions together. The controls address different questions. Neither establishes that the identity is correct.

[Orla output](checks/section-response-orla.txt) · [Arun output](checks/section-response-arun.txt) · [Verification](checks/section-report.txt) · [Validator](checks/glb-section.txt)
