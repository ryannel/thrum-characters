# How strongly does the shape follow a depth edit?

[Study](README.md) · [Every measured patch](response.csv) · [Method key](README.md#method-key) · [Reproduction](reproduction.md)

The first four and ten-camera fits transfer much more of both patches than study 75. All depth-disabled pairs export identical bytes. The narrow recess loses more of its signal than the broad rise. Their widths, amplitudes, locations and signs differ. This test alone cannot separate those effects.

![Depth-only perturbation, saved observations](response-saved.jpg)

## What changes

Apply two smooth displacements to a separate copy of the known subdivided head. The first is a rise of 3.125 mm with σ = 6.25 mm. The second is a recess of 2.1875 mm with σ = 2.8125 mm. They lie at opposite offsets of 23.75 mm from the midline, 42.5 mm above the pupil line. Render before and after each change in the recovered cameras. Add the difference to decoded range on common valid rays. Subdivision and sampling reduce both peak values. No portrait, landmark, normal, mask or source file is edited.

The original solver repeats its own internal re-estimation. The new fits use fixed cameras and calibration. The visibility pass recomputes peer votes after the edit. The supplemental close fields remain absent on the replacement-only runs. We read the before and after GLBs and render the exposed skin and eye inserts on the common solver grid. The [two plotted](response-saved.json) [sections](response-direct.json) give the full signed samples in millimetres.

For each patch, the response coefficient is the dot product of requested and actual changes divided by the squared norm of the requested change, over a radius of two σ. A value of one means unit gain along that signal. A wrong shape can also have unit gain. The [CSV](response.csv) includes residual RMS, samples and spill into the annulus from three to four σ. Core values are means within half a σ. Remote P95 measures absolute change outside both four-σ discs. The last column counts changed hit status in the front test.

## Saved observations, original close camera

### Orla

Requested mean cores are 2.767 and -1.465 mm on this export. The CSV records each pair separately.

| Fit | Rise gain | Recess gain | Rise mm | Recess mm | Remote P95 mm | Hit changes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Study 75](orla/intervention/legacy.json) | 0.176 | 0.038 | 0.342 | -0.041 | 0.4253 | 18 |
| [75 without depth](orla/intervention/disabled.json) | 0.000 | 0.000 | 0.000 | 0.000 | 0.0000 | 0 |
| [Depth off](orla/intervention/off-variants.json) | 0.000 | 0.000 | 0.000 | 0.000 | 0.0000 | 0 |
| [Four](orla/intervention/four-variants.json) | 0.903 | 0.590 | 2.263 | -0.717 | 0.0107 | 0 |
| [Four + obliques](orla/intervention/ring-variants.json) | 0.906 | 0.597 | 2.275 | -0.726 | 0.0088 | 0 |
| [Four + poles](orla/intervention/poles-variants.json) | 0.891 | 0.578 | 2.235 | -0.704 | 0.0092 | 0 |
| [Ten](orla/intervention/ten-variants.json) | 0.894 | 0.582 | 2.248 | -0.710 | 0.0089 | 0 |
| [Ten, checked](orla/intervention/ten-variants.json) | 0.894 | 0.582 | 2.248 | -0.710 | 0.0089 | 0 |
| [Coupled](orla/intervention/saved-extra.json) | 0.892 | 0.666 | 2.359 | -0.835 | 0.0109 | 0 |
| [Visibility](orla/intervention/saved-extra.json) | 0.960 | 0.698 | 2.552 | -0.889 | 0.0086 | 0 |
| [Directional](orla/intervention/saved-extra.json) | 0.861 | 0.563 | 2.215 | -0.689 | 0.0127 | 0 |

### Arun

Requested mean cores are 2.778 and -1.663 mm on this export. The CSV records each pair separately.

| Fit | Rise gain | Recess gain | Rise mm | Recess mm | Remote P95 mm | Hit changes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Study 75](arun/intervention/legacy.json) | 0.137 | 0.215 | 0.248 | -0.236 | 0.2057 | 30 |
| [75 without depth](arun/intervention/disabled.json) | 0.000 | 0.000 | 0.000 | 0.000 | 0.0000 | 0 |
| [Depth off](arun/intervention/off-variants.json) | 0.000 | 0.000 | 0.000 | 0.000 | 0.0000 | 0 |
| [Four](arun/intervention/four-variants.json) | 0.886 | 0.579 | 2.227 | -0.743 | 0.0085 | 0 |
| [Four + obliques](arun/intervention/ring-variants.json) | 0.881 | 0.597 | 2.233 | -0.772 | 0.0069 | 0 |
| [Four + poles](arun/intervention/poles-variants.json) | 0.874 | 0.572 | 2.210 | -0.736 | 0.0080 | 0 |
| [Ten](arun/intervention/ten-variants.json) | 0.873 | 0.589 | 2.218 | -0.764 | 0.0084 | 0 |
| [Ten, checked](arun/intervention/ten-variants.json) | 0.873 | 0.589 | 2.218 | -0.764 | 0.0084 | 0 |
| [Coupled](arun/intervention/saved-extra.json) | 0.874 | 0.633 | 2.328 | -0.850 | 0.0081 | 0 |
| [Visibility](arun/intervention/saved-extra.json) | 0.869 | 0.676 | 2.480 | -0.922 | 0.0103 | 0 |
| [Directional](arun/intervention/saved-extra.json) | 0.851 | 0.570 | 2.226 | -0.761 | 0.0074 | 0 |

## Replacement alone, sheet front

![Depth-only perturbation, replacement inputs](response-direct.jpg)

### Orla

Requested mean cores are 2.764 and -1.512 mm on this export. The CSV records each pair separately.

| Fit | Rise gain | Recess gain | Rise mm | Recess mm | Remote P95 mm | Hit changes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Depth off](orla/intervention/directOff-variants.json) | 0.000 | 0.000 | 0.000 | 0.000 | 0.0000 | 0 |
| [Four](orla/intervention/directFour-variants.json) | 0.901 | 0.617 | 2.273 | -0.772 | 0.0028 | 0 |
| [Ten](orla/intervention/direct-variants.json) | 0.892 | 0.624 | 2.264 | -0.785 | 0.0025 | 0 |
| [Ten, checked](orla/intervention/direct-variants.json) | 0.892 | 0.624 | 2.264 | -0.785 | 0.0025 | 0 |
| [Coupled](orla/intervention/direct-extra.json) | 0.880 | 0.675 | 2.335 | -0.866 | 0.0054 | 0 |
| [Visibility](orla/intervention/direct-extra.json) | 0.947 | 0.760 | 2.497 | -0.973 | 0.0049 | 0 |
| [Directional](orla/intervention/direct-extra.json) | 0.838 | 0.574 | 2.157 | -0.736 | 0.0037 | 0 |

### Arun

Requested mean cores are 2.775 and -1.799 mm on this export. The CSV records each pair separately.

| Fit | Rise gain | Recess gain | Rise mm | Recess mm | Remote P95 mm | Hit changes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Depth off](arun/intervention/directOff-variants.json) | 0.000 | 0.000 | 0.000 | 0.000 | 0.0000 | 0 |
| [Four](arun/intervention/directFour-variants.json) | 0.903 | 0.590 | 2.287 | -0.790 | 0.0033 | 0 |
| [Ten](arun/intervention/direct-variants.json) | 0.902 | 0.600 | 2.310 | -0.810 | 0.0031 | 0 |
| [Ten, checked](arun/intervention/direct-variants.json) | 0.902 | 0.600 | 2.310 | -0.810 | 0.0031 | 0 |
| [Coupled](arun/intervention/direct-extra.json) | 0.878 | 0.578 | 2.366 | -0.806 | 0.0037 | 0 |
| [Visibility](arun/intervention/direct-extra.json) | 0.970 | 0.654 | 2.629 | -0.907 | 0.0063 | 0 |
| [Directional](arun/intervention/direct-extra.json) | 0.869 | 0.557 | 2.268 | -0.771 | 0.0036 | 0 |

## Other input substitutions

Each case compares two checked GLBs with identical input files. Where available, the close portrait camera supplies the measurements. The original sheet alone uses its own front.

| Person | Fit | Rise gain | Recess gain | Rise mm | Recess mm | Remote P95 mm | Hit changes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Orla | [Replacement + close](orla/intervention/alternative-variants.json) | 0.843 | 0.510 | 2.100 | -0.613 | 0.0071 | 0 |
| Orla | [Original sheet only](orla/intervention/solo-variants.json) | 0.898 | 0.637 | 2.280 | -0.791 | 0.0025 | 0 |
| Orla | [Changed depth wording](orla/intervention/same-variants.json) | 0.838 | 0.489 | 2.075 | -0.586 | 0.0068 | 0 |
| Orla | [Repeat depth](orla/intervention/repeat-variants.json) | 0.862 | 0.520 | 2.140 | -0.608 | 0.0091 | 0 |
| Arun | [Replacement + close](arun/intervention/alternative-variants.json) | 0.850 | 0.587 | 2.114 | -0.782 | 0.0060 | 0 |
| Arun | [Original sheet only](arun/intervention/solo-variants.json) | 0.903 | 0.628 | 2.309 | -0.820 | 0.0025 | 0 |

## Interpretation

The visibility pass recovers more of the recess on all four sets. On the two replacement sheets the gains are 0.760 and 0.654. The [directional pass](directional.md) improves whole-view relief on all main cameras and reduces the response to both deliberate edits on all four sets. Thus a better population score can coexist with weaker transfer of a known local shape. None of the edited exports replaces an original or enters the viewer.

[First intervention](checks/interventions.txt) · [Saved follow-up](checks/edited-saved.txt) · [Replacement follow-up](checks/edited-direct.txt) · [Variant replays](checks/edited-variants.txt) · [Validation](checks/revalidation.txt)
