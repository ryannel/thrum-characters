# Which dental gaps are in the sculpt?

25 December 2026. **The upper centre gap was already in the mesh.** On the same Nessa master, close the facing surfaces once in the bind pose and keep them rigid throughout the delivery. Minimum separating distance dropped from 0.319 to 0.164 mm. First visible tooth identity improved modestly in all five smile views. Some rays got worse. Side silhouettes, exposed gum, lower enamel, tongue shape and the skin are unfinished. This is a development result.

[Before and after](../../.cache/review111/confirm1/centre.jpg) · [Five views](../../.cache/review111/confirm1/views.jpg) · [All measured regions](http://127.0.0.1:5301/?study=contacts1&case=smile%2Flow) · [Interactive form and motion](http://127.0.0.1:5305/?frame=17&region=mouth&yaw=10&map=1&field=form) · [Relit take](../../.cache/review101/livepose22/orbit.mp4) · [Reimport comparison](../../.cache/review106/ridgefilm/motion.mp4)

The editable local file is [rigid1](../../.cache/sculpt98/nessa/rigid1/Nessa.blend). The [GLB](../../.cache/review106/ridgeclip/portrait.glb) is a portrait playback experiment at cage resolution. It does not carry the full body, full-resolution folds or optical eye assembly. Private inputs, local CPU and Blender only, zero new provider spend.

## Separate space from visibility

An image seam can indicate geometry, lighting, partial visibility or a different tooth. [Stappert and colleagues](https://pubmed.ncbi.nlm.nih.gov/20814600/) report a contact **area** with a variable vertical extent in a small adult sample. Their mean heights were 4.2, 2.9, 2.0 and 1.5 mm from central/central out to canine/first premolar. No such average specifies this subject's dentition. Use this to motivate checking more than the nearest point.

* Find a separating plane for each pair. Project opposing triangle surfaces onto the same plane from opposite directions. Measure the intervening space at two sampling phases, 0.04 mm pitch. In the central pair the height with clearance ≤0.20 mm grew from zero to 1.36 and 1.40 mm. Projected areas grew from zero to 0.614 and 0.622 mm². This is **near** contact with a mesh safety margin. An extracted slope or dark pixel is never called a physical gap.
* Separately measure gaps on rows with two uninterrupted labelled runs in the picture. Exclude rows with intervening crowns, splits, overlap or no support. Keep the data and the failure reasons in `survey*/joint.json`. See the [triangle probes](../../pipeline/inspection/proximal.py), [initial bands](../../.cache/review111/survey1/bands.png) and [new bands](../../.cache/review111/survey6/bands.png).
* Use [bounded local displacements](../../pipeline/harness/proximal_shape.py) on the two facing sides, with the original topology. Check the composed geometry, including triangle normals, relative areas and separating distances. The selected minimum normal cosine was 0.9394 and area ratios were 0.592–1.292. Never keyframe tooth shape or use a separate camera for a crown.

## Failures and selection

1. A uniform 55% approach (`approx1`) narrowed the centre but regressed five numbered tooth/view readings and the turned EE upper-edge p95. Centre only (`approx2`) passed the screens with modest coverage.
2. Fit each of the nine anterior joints to the visible upper row by first-hit rendering with every other surface retained. Enumerate three vertical/depth supports, three side choices and five strengths. Keep 373 locally safe alternatives. Choose at most one per joint by integer linear optimization. Each candidate must help at least two views. For each camera require nonnegative total change in positive hits plus signed address hits minus exclusions, and separately bound the losses for each sufficiently supported category. A zero-tolerance ablation with a movement cost (`ridge2`) kept the original centre. The more permissive `ridge1` failed on the lower teeth, AA and visible area. Improving the upper smile alone missed changes in which tissue it concealed.
3. [Add 236 constraints](constrained111.py) from all 21 action/view combinations. Count changes in each material's visible area and in added certain minus removed possible pixels. For the overlap, bound both endpoints of the prior Dice interval using [the shared evidence](../../pipeline/inspection/linear_visibility.py). Use 0.006 for that proposal, 80% of the area tolerance and 0.004 for individual upper observations. Additive predictions could fail when effects overlap. Render the combination, check the exact paired bounds at 0.008, compare the [full inspection desk](../108-evidence/ACCEPT.md), and check contact independently. Seven choices survived in `ridge3`. Predicted and rerendered signed pixel changes matched on all five views.
4. Repeat the incremental fit withholding one angle at a time from the choice and constraints. The signed address changes on the omitted front, left, below, right and turn were +92, +5, +109, +26, +115 pixels. The upstream camera, evidence and earlier geometry have already seen these views. This is an omission check for this particular change. No blind actor test.

## Independent read after reopening

| Smile | Newly correct ID | Lost correct ID | Added enamel on positive rays, net | Extra excluded, net |
| --- | ---: | ---: | ---: | ---: |
| Front | 96 | 0 | 76 | 2 |
| Below | 125 | 0 | 76 | 22 |
| Right turn | 126 | 1 | 80 | 5 |
| Right profile | 31 | 5 | 1 | 0 |
| Left profile | 9 | 0 | 8 | 0 |

ID counts are from `confirm1/reopened.json`. The last two columns are the solver's full first-hit check. Movement inside tolerances is still movement. Keep the six losses and extra excluded rays visible. The full comparison to `fair4` had 912 stable readings and 290 unmeasured. The recovered form is only a local improvement. The broad error in vowel coverage [survives](../109-mandible/README.md).

The new master cleared 673 tests at each of three detail levels in the surrogate, 544 installed checks, 390 intervals, both oblique closure runs and all 28 control pairs. At each level that last test reads 896 positions and 868 swept segments. Coverage is finite. Inspected 130 relit frames and the reloaded portrait. It visibly retains the earlier V in the tongue. The 28,069,640-byte GLB passed validation and both actual imports. Its 253 soft keys and 517 joint samples gave a worst sampled error of 0.039581 mm, with no forbidden pairs in the sampled positions or straight connecting sweeps. [Compare the material sites](rigid111.py) at all 517 times with `fluxclip1`. In both readers and the live samples, 682 upper crown sites exceeded 0.0005 mm change. Maximum 0.57456 mm. Maximum change outside the upper crowns and maximum change in rest-relative movement were both **zero**. Repeating on [compact scratch arrays](../106-articulation/STORAGE.md) gave identical results. Browser checks included reload, playback, view rotation, change of measurement and mobile width.

## Replay

Use the [offline environment](../108-evidence/README.md#offline-replay), `fair4`, `chosen3`, and the same approved caches. Use fresh tags on a populated machine. Records under `.cache/review111` refer to the current geometry and pose stores under `.cache/review107` and `.cache/review109`. Rejected trials remain available for diagnosis.

```sh
c=proof/111-crowns
d=proof/109-mandible
f=proof/106-articulation
export PYTHONPATH=$c:proof/110-anchors:$d:$PYTHONPATH
$p -m unittest tests/test_proximal.py tests/test_proximal_shape.py tests/test_linear_visibility.py
$p $c/joints111.py survey1
$p $d/poses109.py live3 --master fair4 --level 2 --steps 2 --limit .01
$p $c/forms111.py approx1
$p $c/forms111.py approx2 --support mid
$p $c/search111.py ridge1
$p $c/search111.py ridge2 --tolerance 0 --guard .6
$p $c/constrained111.py ridge3
$p $c/joints111.py survey6 --source ridge3
$p $c/omit111.py leave1
$p $r/bind107.py score111a --check ridge3 --targets travel6 travel7 travel8 --sweep
$p $r/master107.py rigid1 ridge3 --full --gate
$p $s/screens108.py cleft1 fair4 rigid1
$p $s/bounds108.py panels1 cleft1 fair4 rigid1
$p $r/other107.py ends1 fair4 rigid1
$p $r/ledger107.py ends1 rigid1 shift1
$p $a/history.py publish contacts1 shift1 --before chosen3 --gate
$p $d/poses109.py live4 --master rigid1 --level 2 --steps 2 --limit .01
$p $c/reopen111.py confirm1
$p $a/intervals.py rigid1 rigidcheck1 --levels 0 1 2 --gate
$p $a/passage.py rigid1 livepose22 --level 2 --size 608
$p $r/oblique107.py inclines1 rigid1 --gate
$p $r/oblique107.py inclines2 rigid1 --gate --probe --step .044
$p $s/ribbons108.py surface6 rigid1 --steps 31 --gate --no-cache
$p $f/samples106.py ridgesample --master rigid1 --steps 4
$p $f/export106.py ridgeclip --source ridgesample --joint-samples
node $f/decode106.mjs ridgeclip
$p $f/decode106.py ridgeclip
$p $f/check106.py ridgeclip three --gate
$p $f/check106.py ridgeclip blender --gate
$p $c/rigid111.py only1 fluxclip1 ridgeclip
$p $f/film106.py ridgefilm --source ridgeclip --compare --movie --pixels 320 --samples 5
$p $f/view106.py --before fluxclip1 --after ridgeclip --port 5305
# In a second terminal with the same environment
$p $r/browser107.py ridgeverify --port 5305
```

Wall seconds on the study machine, overlapping where independent. Initial survey 4.79, trial forms 5.66 and 5.53, unrestricted searches 9.71 and 9.61, constrained 29.20, omissions 28.13, swept surrogate 46.61, build 80.90, reprojection 22.18, new paired bounds 4.22, reopened ID check 6.95 after 9.12 pose extraction. Interval check 132.74, relit orbit 134.01, oblique runs 85.23 and 106.54, all pairs 939.65. Capture 48.78, export 3.50, Three.js and Blender decodes 3.59 and 1.75, checks 24.07 and 23.75, material comparison 3.62, relit comparison 99.84. Full suite after these changes passed 2,537 tests with two skips.
