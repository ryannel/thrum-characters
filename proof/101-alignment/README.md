# Does the performed surface change like the reference?

24 December 2026. Start here for inspection across versions. The first demonstration uses Nessa, the fictional adult from [the casting study](../100-cast/README.md). [Camera split](../100-cast/ANGLES.md) and [sensor receipts and costs](../100-cast/ACQUISITION.md) apply. This is a private development set. The author of the reference set specifically flagged missing movement of the whole face in the three-quarter smile, poor profiles, an implausible open vowel and disappearing skin detail. A clear contact sweep had let these problems through.

For new measurements see [whole-body frame diagnostics and playback](MECHANICS.md), [visible eye tissue and socket depth](ORBIT.md), [depth and camera disagreement](PARALLAX.md), [crease placement and quiet skin](LINES.md), [contact ancestry, compression and resolution](RESOLUTION.md), [lip motion and contact](TRAVEL.md), [source disagreements and silhouette travel](SOURCES.md), [cast regression and animation playback](TRANSFER.md), [fine expression detail across cameras](DETAIL.md), [acquisition and partition](ACQUISITION.md), [moving shoulders, torso and legs](BODY.md), [tooth and tongue occlusion](MANDIBLE.md), [tongue motion](VOWEL.md), [coordinated expression](RESPONSE.md), [eyelids and gaze](PASSAGE.md), [mouth surfaces](ORAL.md) and [whole-body volume](VOLUME.md).

## Reproduce the first comparison

The commands use only local, previously verified observations and editable masters. All private results are in `.cache/review101`. The older `fold9` and newer `vd8a` recordings already have the labels `head2` and `head1` respectively. New evaluations need fresh labels. The command below builds a new parallel comparison. Running a check cannot launch inference or rent a pod.

```sh
export THRUM_OFFLINE=1 HF_HUB_OFFLINE=1 THRUM_SCULPT_SET=nessa
export PYTHONPATH=proof/101-alignment:proof/100-cast:proof/83-body:proof/98-sculpt:pipeline
s=proof/101-alignment
p=.venv/bin/python
$p -m unittest tests/test_inspection.py
$p $s/expression.py --master fold9 --label initial1 --actions smile aa sad oo
$p $s/expression.py --master vd8a --label later1 --actions smile aa sad oo
$p $s/history.py publish revision1 later1 --before initial1
$p $s/history.py serve
```

Open the [three-quarter smile](http://127.0.0.1:5301/?study=expression&case=smile%2Fright45) or [AA](http://127.0.0.1:5301/?study=expression&case=aa%2Fright45). The original desk is `expression`. Select `revision1` for the replay. If already running, refresh the desk after publishing. `$p $s/desk_check.py ui4 --study revision1` exercises the stage switch, missing-result filter, deep link, image decode and desktop and small-screen layouts. The first browser test polled the image too soon. The second used a string evaluator blocked by the local content policy. The final test waits on an element without weakening that policy.

The viewer exposes only named reports and display files pinned during publication. It validates hashes before serving. Pass `--gate` to `publish` to return status 2 when a comparison contains a regression or lost coverage. This is a strict signal to inspect. Missing or weak measurements have their own statuses and do not establish fidelity. All stages keep an asset digest, camera and pose identities, measurement code hashes, units and scale. Never mix a new method with an older measurement contract. Re-run both masters with the same checks. Every test keeps the actor, split, action, camera, region and channel. A removed row stays visible as lost. Rejected captures keep their reasons.

## Why these measurements

* Freeze the neutral head camera and region map. Project the same neutral and posed photographs and the actual reopened Blender vertices at the requested subdivision level. The two masks must overlap. Exclude extreme grazing incidence, disocclusion and gross mismatch at rest. The regions follow the eyes, mouth and subject scale. Side L is the subject's left. Bins such as masseter denote surface locations. They do not measure an individual muscle.
* Compare the two normal estimates, one from the direct image and one from a mirrored input. Restore original aspect, rotate the vectors with the registration and sample at matched scale. The surface turn is the change in angle from rest. Its error compares vectors, so opposite directions matter. Compare optical depth from the two point maps independently, at the registered pitch, removing one additive change over the crown and posterior head. Keep the two scales separate. Gold is closer to the camera. The reference depth is a prediction in model millimetres. It cannot certify true displacement.
* Compute a local sensitivity bound from the registration residual and measured gradients. Combine this with disagreement between mirrored readings and, for range, depth scatter on the stationary anchor. The two readings share weights and are correlated. This is a stress test, not a calibrated confidence interval. The low camera can change range over the entire neck. Validate a regional result in another direction before treating it as anatomical evidence.
* Compare skin travel separately. Track visible texture in both directions. Test patch correlation, nearby consistency, cycle error and visibility of the original material point after motion using perspective-correct barycentric interpolation. An empty cheek region on an edited photograph counts as insufficient evidence. No flow is interpolated across those missing observations. The broad expression maps are measured on fixed optical rays. They must not be interpreted as physical skin strain.
* For quantitative details read the per-check `details` field or hover the corresponding table row. `observed` and `mesh` are median magnitudes. `observed_signed` and `mesh_signed` retain the median depth sign. `median_error` and `p90_error` compare paired samples. `gain` projects the candidate onto the observed change on detectable samples. It differs from the ratio of the two medians. A weak signal is reported below 2° or 1.3 mm or when dominated by uncertainty. Initial review tolerances are 1.25° for normal change, 0.7 mm for depth and 0.8 mm for material travel. These provisional triage settings have no clinical or perceptual validation.

## First evidence

Two 30.5 s local replays, $0 additional cost. Each observed 20 camera pairs in four gestures at subdivision one and kept two high-angle rejections in a separate state. Of 2,642 rows, 1,639 stayed within the regression tolerance, 693 were unmeasured, 162 were flagged worse, 121 improved, 21 lost coverage and six became measurable. These are correlated regional tests. Never use a majority vote as a release criterion. For example, the newer smile had improved the [earlier landmark score](../100-cast/VIEWS.md) while median error of the surface turn increased by 9.3° on the left nasolabial region in the corresponding profile. Right malar error increased by 6.5° in the right oblique. Inspect the mask as well as the numbers.

On the right cheek in the newer smile the front and right oblique estimates move toward the lens by about 4.3 and 3.2 mm, versus 1.3 mm on the mesh in each. The reference patch sits nearer the lower lid. The outer eye shows too little relief. The brow patch on the mesh turns more than the estimate in both cameras. The central forehead signal is weak frontally, and varies by camera. Inspect `.cache/review101/head1/smile_right45.jpg` at native resolution. Repeated image texture does not establish a moving muscle, and the smooth estimator maps do not establish the absence of wrinkles. The [surface review](../../.agents/skills/thrum-surface-review/SKILL.md) addresses those scales.

The nine initial synthetic checks exercise motion under known translation, occlusion, arbitrary depth gauge and scale, absent evidence, reversed motion, excess, attenuation, exact movement, tracking failure, source mismatch, split mismatch and lost coverage. They establish sensitivity to those injected faults. Character transfer is a separate experiment.

## Inspect a revision across views

Open [the pose and width matrix](http://127.0.0.1:5301/?study=movement&case=bend%2Ffront&map=open), [cheek motion](http://127.0.0.1:5301/?study=expression&case=smile%2Fright45&map=open) or [oblique tongue visibility](http://127.0.0.1:5301/?study=ray1&case=aa%2Fright45&region=tongue). The top matrix can narrow the comparison to a single measure. Cells show the number of flagged readings over measured readings. The arrow counts regressions and coverage loss. Selecting a cell brings up the evidence and its table. A dash means no reliable measurement. Review suspect signals against their cameras. Select the earlier or candidate plate, fit width for scrolling, or use 1:1 for native scale. Table errors refer to the two report stages, independent of which plate is displayed. The URL keeps the active case, stage, metric, filters and zoom.
