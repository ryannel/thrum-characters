# How much of a moving limb is the bone alone?

[Right thigh from the front](http://127.0.0.1:5301/?study=seeprofilecbend2&case=bend%2Ffront&region=right+thigh&metric=width&zoom=width) · [Disputed depth at the side](http://127.0.0.1:5301/?study=seeprofilecbend2&case=bend%2Fside&region=right+thigh) · [Reach](http://127.0.0.1:5301/?study=seeprofilecbend2&case=reach%2Ffront&map=open)

24 December 2026. A leg that appears to bulge during a squat may just be turning toward the camera. Test the reference against the reopened mesh and against the same resting skin rotated rigidly with one bone. These are local controls for individual regions. The rigid condition is deliberately incapable of flexing any muscle.

## Findings on Nessa

Change from stand to bend. Each entry is the median of paired differences on common stations in camera space. Width and rise are in model mm.

| Right thigh | Reference | Second detector for width, mirror for rise | Posed `bend2` | Rigid |
|---|---:|---:|---:|---:|
| Frontal projected width | +22.1 | +21.0 | 0.0 | −2.0 |
| Frontal rise from depth | +15.5 | +17.1 | +10.1 | +10.2 |
| Frontal rise from normals | +17.7 | +19.3 | +9.8 | +9.2 |
| Side rise from depth | +118.9 | +115.4 | +0.7 | +0.5 |
| Side rise from normals | +27.3 | +26.8 | +0.6 | +0.4 |

* Most apparent frontal rise on the mesh is also present in the rigid replay. Front width is flagged missing beyond the rigid control. Both forearms, the other thigh and the shins have separate controls. A smaller area of severely compressed skin at the knee in [the motion test](MECHANICS.md) did not establish the rest of the leg.
* The side view has incompatible depth and slope on 49% of the source stations in the worst repeat. Suppress every automatic body inference there, including width. A curve can cross the surface of another limb. At the back of the right thigh, 33% of shared samples conflict in one repeat. In front, registration is marked caution. The movement in the photographs is not identical to the rig. The reference wears a fitted outfit. These data do not establish that one should expand the thigh by 22 mm.
* In the exploratory run without a rigid control the front measurement had 64 stations, a depth change of 18.1 mm and a normals change of 16.6 mm. Carrying the whole neutral body rigidly with a single bone let the rotated arm block every usable side section. Isolating the neutral limb with guarded cuts gave 43 common stations there and 60 in front. Changes in visibility change the estimates.
* On the original `glideeye2` versus `bend2` there are eight improvements, five regressions, 79 stable and 164 unmeasured checks. This covers two actions, four development cameras, eight segments and four channels. These share pixels, fits and the same underlying photographs. They do not constitute independent trials. No new subject, blind test or paid call.

## Measurements

1. Preserve [camera selection, intake, anatomical side and joint uncertainty](BODY.md). Carry both endpoints on the actual Blender skeleton, on the primary image landmark estimates, and separately on an alternate landmark reading. Each station denotes the same fraction of projected segment length. A visible station is not a tracked piece of skin. Reject short support, hidden outlines and grazing rays.
2. On each of 91 stations intersect the two sides of the limb. Sample 41 points on its central 68%. For each point record depth relative to the centre, then independently integrate the component of normal slope along the chord. The mean of the two ends measures rise above the line between them. Also check the interior. Two wrong ends can cancel each other. Dark lines or colour are never substituted for displacement.
3. Compare visible depth with integrated slope at both endpoints of the performance. Flag a station for a profile discrepancy at the 85th percentile above the greater of 5 mm and 4.3% of width. Withhold automatic grading above 28% conflict in any repeat, including on the model. Check all source results and also their subset shared with the mesh. Keep numbers for rejected cases. Mirrored images share network weights. Neither approach gives ground truth.
4. Keep raw projected changes. Report a secondary form reading in percentage points of width after an axial correction. For a tilted, extruded cylinder the apparent rise is inflated by the secant of the tilt out of the picture plane. Estimate the cosine separately from centre depth and from longitudinal slope. On tapering, twisted or covered limbs this is only a sensitivity probe. Reject severe foreshortening and conflicting axial estimates.
5. For each column subtract the projected change due to rigid rotation about the appropriate bone, leaving the measured change beyond that control. Use medians of **paired** differences. Subtracting separately reported medians can give a different value. Require consistent sign and agreement among repeats before declaring a missing response. The plate shows raw changes. Hover in the desk for the residual, repeat sensitivity and flags. The contribution may also come from perspective, different joints or clothing. Do not fit the interpretation as a muscle label.
6. For cross-version comparison, retain absolute errors per station in the report. Compare medians on the exact intersection of station IDs in both versions. Losing more than one in ten earlier stations is lost coverage even if other newly visible sections replaced them. Keep the individual masks, pixel coordinates, measurements, estimated tilt and profiles in private per-case NPZ files. Those diagnostics are for inspection. The immutable report and plates are the indexed evidence.

## Offline replay

Set the [environment](README.md) and obtain the [pose ledger](BODY.md). Use fresh names. First published controls `sectioncglideeye2` and `sectioncbend2` took 26.78 and 38.36 seconds on this machine. Review both views under the [moving lights](MECHANICS.md). The last command exits 2 on a regression or lost signal.

```sh
$p -m unittest tests/test_sections.py tests/test_inspection.py
$p $s/limbs.py glideeye2 oldsection --placements postures3
$p $s/limbs.py bend2 newsection --placements postures3
$p $s/history.py publish sectionreview newsection --before oldsection
$p $s/desk_check.py checksection --study sectionreview --sample bend/front
$p $s/history.py publish sectionreview newsection --before oldsection --gate
```

Tests include a rigid analytic tube that appears to bulge, actual missing and reversed growth, incompatible depth on both flanks with cancelling errors, hiding a portion of the reference, replacing old measurements with an equal count of new ones and disjoint surface samples. Results on synthetic fixtures establish sensitivity to those injected faults alone.

The first interface check tried to poll with a string expression forbidden by the desk security policy. The revised check reads the live scroll position and also caught a case opening in fit-to-page mode with no scrollable chart. The final pass verified material jumps, paired counts, chart selection across reload, desktop and mobile layouts against the real loopback server. See private review capture `uiweak3`.
