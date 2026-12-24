# Following the body through a performance

24 December 2026. Compare the [incorrect squat](http://127.0.0.1:5301/?study=postures&case=bend%2Ffront) with the [second attempt](http://127.0.0.1:5301/?study=postures&case=planted%2Ffront). Inspect the [resulting thigh](http://127.0.0.1:5301/?study=response&case=bend%2Ffront&region=right+thigh) and the [shoulder in a turn](http://127.0.0.1:5301/?study=response&case=reach%2Fturn&region=shoulder). The two stages are the raw linear rig with pose correctives muted, and the same rig with its recorded corrective controls active. The script reopens the master for each run. Photograph generation and material trials are separate. See [the receipts and view split](ACQUISITION.md).

## Replay

Set up the [offline environment](README.md). Select the same placement ledger for both stages. The existing runs are `postures2`, `spans2` (raw) and `spans1` (active). Use new labels for new runs. A pose audit takes roughly 5 seconds and a surface run takes about 15 seconds per master once the independent silhouettes are cached. For an unseen motion series first instantiate the plate adapter for that actor and its labelled clip. The study adapter rejects a different master identity using Nessa’s references.

```sh
$p -m unittest tests/test_inspection_charts.py tests/test_inspection_body.py
$p $s/pose101.py vd8a bodyanchors
$p $s/joint_surface.py vd8a bodyraw --placements bodyanchors --mode raw
$p $s/joint_surface.py vd8a bodyactive --placements bodyanchors
$p $s/widths.py bodyraw bodyactive legwidths
$p $s/history.py publish testposes bodyanchors
$p $s/history.py publish testbody bodyactive --before bodyraw --gate
```

### Distinguish the attempted pose, the photographed pose and the driven body

* The rest, reach and squat map to frames 1, 43 and 100. In the source image, [Sapiens2](https://github.com/facebookresearch/sapiens2/blob/main/docs/POSE.md) supplies shoulders, elbows, wrists, hips, knees and ankles. The wrist order is right 41 and left 62. Slots 9–14 are hips, knees and ankles. Verify anatomical sides in the overlay. Keep the requested yaw and solve one robust uniform framing and translation per photo against the recorded bones. A projected length is in the rig's scale. An image has no independent absolute ruler.
* Retain every attempt. A bounded residual over all landmarks ranks the alternates without reading a single surface score. The right profile improved from wrist misses of 253 and 411 mm to 28 and 31 mm. The underspecified squat turned outward. Knee misses in the front fell from 178 and 196 to 20 and 25 mm once the lateral photograph was also provided. The second rear attempt was a standing pose. A reverse view of the frontal attempt ranked highest of the three rear poses. There is still obvious disagreement about the forearms and depth of flexion.
* Test individual segments. A short projection does not constrain an angle well. A change of axis above 16°, endpoint miss over 5.4% of subject height or large projected length mismatch blocks the segment. Smaller discrepancies are retained as cautions with per-channel stress tests. These are engineering choices for triage. The individual pose scores remain even in blocked regions. Independent MediaPipe joint visibility below 0.35 or disagreement above 3.2% of height also suppresses the local surface comparison. In the reverse squat, the first detector alone assigns high wrist confidence despite invisible hands. Treat correlated detector mistakes as possible even when estimates agree.
* For every eligible segment, hinge or trunk, carry a chart with the two sets of observed and rendered joints. Follow the individual axes, with a transverse axis shared by both halves of a hinge. Keep cross sections fixed in millimetres. Measure the foreground from a separate silhouette estimator. Require the visible mesh to belong to the correct material band assigned on the rest skin. Reject nearby occluders, weak support and mismatched rest normals. A correspondence between two chart stations does not prove that the same skin cell is visible.
* Repeat the normal and point map estimates with each photo reflected, then return them to the original coordinates. Convert point map depth to camera mm by a robust vertical baseline. Within a chart compare local normal changes in a frame co-rotating with the mean facing direction. Compare relief changes after removing a constant and a linear tilt in range. Keep the whole-chart turn separately and the discarded plane in the report. Thus a broad tilt cannot masquerade as local surface bulging, but the removal can also hide a very broad genuine change. Compare direction, gain, median paired residual, 90th percentile, coverage, repeatability and sensitivity to joint placement. The marks indicate projection, never a recovered force, internal attachment or physiological diagnosis.
* For visible projected widths require two valid **outer** boundaries at the same station on all six estimates (two frames times image, second-detector chart and rig). Reject clipped or merged bands visible in the mesh, narrow background gaps and insufficient paired rows. Natural overlap in the image may still bias a silhouette. Quantify detector sensitivity. Report rest and posed errors as well as change. The median of differences generally differs from the difference of medians.

### Development findings

Sixteen attempted full figures feed eight independent neutral to action comparisons. Of 184 body charts 65 are rejected for pose, 15 for independent detector disagreement and eight have poor common support. Ninety-six retain overlap. A usable width does not imply reliable normals, and vice versa. All 1,104 checks including the missing ones remain in each record. Switching correctives on produced 24 regressions, eight improvements, one new measurement, 313 stable readings and 758 unmeasured checks. This includes noisy estimates and correlated regions. No majority vote.

| Right leg, squat | Photo Δ | Linear Δ | Driven Δ | Jointly visible rows |
| --- | ---: | ---: | ---: | ---: |
| Thigh front | +22 | −1 | −2 | 70% |
| Thigh rear | +20 | −2 | −2 | 62% |
| Thigh profile | +50 | 0 | −6 | 49% |
| Knee front | +16 | +4 | +2 | 100% |
| Knee rear | +2 | +4 | +4 | 100% |
| Knee profile | +62 | +36 | +14 | 73%, weak |

Rounded projected mm. For the front knee the differential normal pattern tracks the reference direction strongly (cosine 0.966) but the median paired angular error is still 9.6° and the width is too static. A developmental build called this close based on correlation. The frozen test also requires a small residual and tail. The raw skin folds at the back of the knee. The corrective removes that sharp hinge and costs volume. The projected thigh disagreement across angles is consistent with a loss of fullness in the [closed mesh](VOLUME.md). It does not show how much living muscle would bulge. Strong normal and range differences at the hip coincide with a garment edge. The reference silhouette varies with outfit, body volume, viewpoint, pose and H3 anatomy drift. Treat the results as diagnostic leads. There is also visible framing loss at the hands on the rig in several matched cameras. Do not repair those wrists from a truncated contour.

A first single-view reach left all 15 overlapping turn measurements weak. Do not lower the threshold to get a result. Smaller, stationary detail needs local close-ups, coordinated poses and repeat observations. The tests inject known tilt, depth-scale changes, hidden bands, uniform registration differences, non-rigid bulges, direction reversals, a collapsed width, disappearing evidence, a foreshortened link, left/right permutation hazards and an incorrect knee. Retain the angular and range pairs, plate hashes and all coverage losses when comparing revisions.

### Freeze

The candidate is `vd8a` at level 1 with the recorded pose channels. The comparison is `--mode raw`. Fixed body rules `8ff0c8e910321fb84466f900641c29febd8084b42c0cfbd587c650f445c2dbe7`, same templates for charts and uncertainty. Use `--split reserved` on *both* commands and a new placement label. The left oblique is a camera test on Nessa. It cannot certify transfer to another character. Do not use a raw cross-camera width difference to design an anatomical corrective.

### Frozen camera result, then an intake correction

Commit `9d0368c` first evaluated the three held-out pictures with the rules above. `hiddenpose1` and `hiddenbody1` / `hiddenbody2` preserve the original [frozen measurements](http://127.0.0.1:5301/?study=sidetest&case=bend%2Fcheck). The scripts reported 12 regressions, 82 stable, one new and 181 unmeasured checks. This includes a defective source. Only 39% and 35% of the left and right knee cross sections could be compared on the new squat. Left knee width increased by 35.8 mm in the picture versus 17.9 on the rig. The left hip turn error increased from 17.58° to 19.48° with the corrective. Neither thigh had enough paired outline crossings for the earlier width test. This view cannot verify the frontal thigh result.

The new reach was visibly corrupt. Two wrists missed by 152 and 200 mm, and both arms failed the pose test. But the reader found exactly two wrists by construction, discarded other connected components and kept scoring nine lower-body and torso charts. **It missed a detached extra forearm.** Do not draw any motion conclusion from that photo, even if the table has numbers. The left oblique is now a regression camera.

The follow-up [intake check](http://127.0.0.1:5301/?study=contamination&case=reach%2Fcheck) identified a 7,140 pixel fragment at native sensor resolution. It looks for large separate regions inconsistent with the studio border, well outside the main silhouette. It tests mirrored normal agreement and normal variation inside each region. It does not infer a body part count. Questions about the background or an unconfirmed component also withhold a frame. This assumes a relatively neutral backdrop and sufficient chromatic separation. It can miss attached extra fingers or objects of the background colour and can flag legitimate props. It has not been tested for general detection of image-model failures. The 16 development images had no detections. `spans3` and `spans4` matched the original numeric results exactly. The new [blocked view](http://127.0.0.1:5301/?study=recheckside&case=reach%2Fcheck) has a rejection record and no body charts. The new command requires a placement ledger produced with the same intake check. This rerun is a regression test, not a second blind success.

```sh
$p $s/pose101.py vd8a extraangle --split reserved
$p $s/joint_surface.py vd8a extraresponse --placements extraangle --split reserved
$p $s/history.py publish testangle extraresponse
```

The study timings for the expanded development runs were 10.83 s placement, 18.03 s driven surface and 17.73 s raw. Check `ui10` and `ui11` for local browser inspection. The [live matrix](http://127.0.0.1:5301/?study=movement&case=bend%2Ffront&map=open) uses counts over measured rows, separate from the number of lost or worse measurements. Choosing a cell filters the table and links to the chart when it exists. An empty cell cannot establish that the region is good.
