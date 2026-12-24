# Which movement is missing or excessive, and when?

24 December 2026. Use [Nessa at the back of the right knee](http://127.0.0.1:5301/?study=limb1&case=bend%2Fbody&frame=96&region=right+knee+back&metric=compressed), [Orla-E under the same test](http://127.0.0.1:5301/?study=elimb1&case=bend%2Fbody&frame=96&region=right+knee+back&metric=compressed), [time traces](http://127.0.0.1:5301/?study=limb1&case=whole%2Fbody&plate=detail) and [photographic agreement](http://127.0.0.1:5301/?study=seelegs1&case=bend%2Ffront&region=right+thigh). A flagged frame opens the motion preview. Step by one frame, change playback speed or switch versions at the same time. Click a frame button on the earlier version to visit its own worst instant. The metric table keeps candidate results in the candidate column.

## Result on two development bodies

`carrier.py` changes the skin armature to dual quaternion and mutes six generated pose correctives at the hips, knees and ankles, retaining the others, including the armpit collision correction. It changes no bones, pose keys or proportions. The result is a useful diagnostic control. It fails the motion review.

| Actor and stack | Largest whole volume loss in bend | Largest torso band loss | Left posterior knee below half length | Right posterior knee below half length |
| --- | ---: | ---: | ---: | ---: |
| Nessa `glideeye2` | 8.27% | 8.15% | 0% | 0% |
| Nessa `carry1` | 2.26% | 5.01% | 18.02% | 19.85% |
| Orla-E `woven4` | 8.10% | 7.74% | 0% | 0% |
| Orla-E `carry1` | 1.94% | 4.40% | 18.69% | 17.48% |

All four worst compression readings on the revised level-one skins occurred at frame 96. This is the fraction of a region's original surface area where the shortest principal stretch drops below 0.5. Folding a knee must compress some material. The location, severity and continuity of that change need further evidence. On the Nessa camera charts the same revision improved 24 checks, worsened 12, left 310 stable and 758 unclear. The profile knee width change improved from +14 to +42 mm versus an uncertain +62. Frontal thigh change stayed essentially flat despite +22 mm in the front reference and +20 from behind. See `widthsc1.png`. A good volume score alone would accept a motion with a flat thigh and bunched knee.

At level one none of the 580 sampled skin frames or 576 adjacent linear sweeps had a detected crossing between non-adjacent triangles. Worst horizontal slip of the marked soles was under 0.002 mm on Nessa. It fell from 0.364 to 0.121 mm on Orla-E. Projected constant-density centre stayed within support. Neither estimate establishes physical balance under acceleration. These are closed skin tests. Use the independent [mouth](TRAVEL.md), [gaze](PASSAGE.md) and [contact](RESOLUTION.md) instruments on internal anatomy. Dual quaternion skinning is a Blender experiment. A fallback using linear skinning needs its own evaluation.

## Measurements

* Retain original material patch identities on all 145 consecutive frames at 24 fps. Confirm the parent quad order, compare fixed and Blender's live triangulation, query linear sweeps on fixed faces and keep individual pair indices with patch names. Detailed frame records live in `frames.json`. A changing diagonal does not reassign the reference material. The stable topology and skeletal transforms are part of the paired comparison. Do not mix takes or levels.
* Follow 66 skin regions. Transform each triangle's centre and normal back through its anatomical anchor. Use the halfway rotation at a hinge, about the distal head. This avoids explaining missing motion by fitting a rigid transform to the skin under test. Report bone-relative normal travel, tangential slide, local surface turn, speed and centred acceleration. Large local travel can be desired. The frame convention itself can introduce apparent motion. The signed normal mean can cancel, so retain tails and source indices too.
* Compute the two principal stretches of each rest triangle in its tangent frame. Track lower 3rd and upper 97th percentiles weighted by rest area, extreme triangle ids, local area change and fraction of material outside the provisional interval 0.5–1.65. Thresholds for review are early alarms, without physiological calibration. The red and blue animation on the right shows area ratio. Opposite principal deformations can cancel in area. The table still detects them. On the left the bands use [signed volume with moving cuts](VOLUME.md). Shared caps cancel exactly. No inferred muscle identification follows from the colour.
* Compare the same plantar samples against their locations at rest. Independently estimate the support hull using current near-floor points. Report bilateral horizontal drift, height travel, missing contacts and missing support. This protocol requires a planted take. A stride needs explicit support phases.
* Read the independent [photographic observations](BODY.md) using the same rig and the same pose receipt. They test projected movement, silhouette width, normal turn and point-map relief for available segments. A front and rear agreement can justify an experiment. A single distorted photo cannot specify the 3D force or the position of a tendon.

## Research and scope

[Local volume preservation](https://onlinelibrary.wiley.com/doi/10.1111/j.1467-8659.2008.01340.x) motivates controlling loss near a joint. [Implicit skinning](https://imagecomputing.net/old_storage/old_website2/publications/2013_siggraph_skinning/index.html) motivates treating contact and the nearby bulge together. [Outside-in anatomical rigging](https://www.dgp.toronto.edu/~map/pubs/sca2005/) describes fitting anatomical organization to an existing surface. [SKEL](https://arxiv.org/abs/2509.06607) and [FASCIA](https://arxiv.org/abs/2611.29970) offer stronger internal priors than guesses from a silhouette. FASCIA explicitly models uncertainty in the anatomy predicted from external shape. Even with such priors, measure the effect against the external image and movement. [PhysSkin++](https://arxiv.org/abs/2610.26067) explores learned deformations from physics supervision. It would still need actor-specific constraints and a portable rig solution here.

No external rigs, weights, private media or papers are incorporated in this experiment. [MHR maintainers](https://github.com/facebookresearch/MHR/issues/62) clarified the asset licence. The pinned v1.2.2 common and level-zero archives from [study 98](../98-sculpt/GUIDES.md) contain LICENSE.txt and the latter identifies Apache 2.0. This does not resolve terms for derived models or other software. None of the cited methods was run as a training stage for the results here.

## Replay

Set [the environment](README.md) first. Use fresh labels. To repeat Orla-E substitute `THRUM_SCULPT_SET=E` and `woven4` for the base master and use unique review labels. The photographic adapter currently accepts Nessa only.

```sh
$p -m unittest tests/test_mechanics.py tests/test_inspection_body.py
$p $s/carrier.py glideeye2 savedlegs
$p $s/body_motion.py glideeye2 initialbody --level 1 --video
$p $s/body_motion.py savedlegs testbody --level 1 --video
$p $s/body_report.py initialbody testbody
$p $s/history.py publish bodytrial testbody --before initialbody --gate
$p $s/joint_surface.py glideeye2 initialshape --placements postures3
$p $s/joint_surface.py savedlegs testshape --placements postures3
$p $s/widths.py initialshape testshape shapechange
$p $s/history.py publish shapetrial testshape --before initialshape --gate
$p $s/desk_check.py surfaceui --study bodytrial --sample bend/body
$p $s/clip_check.py motionui --study bodytrial
```

Run each gate independently. Exit 2 identifies a regression. The whole-take summary and the three sections overlap. Do not interpret row counts as independent trials. Camera sweeps use changing framing to include both arms. Never estimate size by comparing pixels from the preview.

First runs in `.cache/review101` used `nm0 nm1 em0 em1` for control cages and `nt0 nt1 et0 et1` for subdivision one. Body motion and movie encoding took 106.58, 103.27, 91.66 and 89.03 seconds at level one. Rigs took 5.48 and 3.12 seconds to save. The two sets of camera charts `spansg2 spanscarry1` took 21.98 and 20.65 seconds. Zero paid spend. Verified all four decoded movies, selected frames, time traces, live frame jumps, paired time retention across reload and desktop and mobile images. This study uses two previously seen development subjects. It establishes no generalization to an unseen actor.

## Posterior knee slide

[Compare the bend with the carrier](http://127.0.0.1:5301/?study=limb2&case=bend%2Fbody&frame=96&region=right+knee+back&metric=compressed), [second body](http://127.0.0.1:5301/?study=elimb2&case=bend%2Fbody&frame=96&region=right+knee+back&metric=compressed), [camera charts](http://127.0.0.1:5301/?study=seelegs2&case=bend%2Ffront&region=right+thigh).

`knee_slide.py` uses one isolated joint rotation per leg from the shared corrective basis. Sum all descendant influences, normalize the quaternion blend with identity about this one pivot, and solve a displacement on the cage and one refinement with both diagonals. The soft lower bound on local stretch is 0.68. Allow the material to move near the joint with a scaled radial falloff. Invert the isolated blended rotation on the corrective vectors. Save a separate editable key per side. The square of the existing bend channel drives it. The retired key itself stays muted. Compare the predicted poses against actual Blender before and after the edit, reset, reopen the original, add just the two keys and save a new master. This is a geometric control. It does not identify a muscle, kneecap path or tendon force.

| Reopened actor | At level one, worst short stretch, left / right posterior knee | Portion below half, either knee | Peak whole volume loss |
|---|---:|---:|---:|
| Nessa carrier | 0.307 / 0.253 | 19.85% | 2.26% |
| Nessa slide | 0.590 / 0.575 | 0% | 2.35% |
| Orla-E carrier | 0.313 / 0.300 | 18.69% | 1.94% |
| Orla-E slide | 0.598 / 0.590 | 0% | 2.04% |

Maximum discrepancy in isolated joint checks below 0.04 mm. Both prototypes (`bend1`) reloaded for 145 frames with zero detected contacts or linear interval crossings on the level-one body surface. Runs `nt2 et2` took 126.15 and 104.94 seconds including local video. Check split and whole traces. Ten readings improved on each, four regressed on Nessa and six on Orla-E. Volume loss slightly increased. On the Nessa camera checks relative to the original `glideeye2`, 23 improved, 12 regressed and 758 remained unclear. The camera test is still open. Residual concerns include widening in the thigh, roughly 5 and 7% of right hip surface compressed below half length at worst, and excessive stretch near the axilla. This is in addition to the failures of the independent face probes.

Saved implementations `bend2` took 12.39 and 6.75 seconds, zero paid spend. Reread the key positions and evaluated vertices of both revisions on both subjects. Maximum coordinate difference under 0.00013 mm at level one on frames 1, 43, 76, 96, 101, 128 and 145. Keep the original runs. Use fresh labels and repeat per subject after creating a carrier as above.

```sh
$p -m unittest tests/test_knee_slide.py
$p $s/knee_slide.py carry1 kneetest
$p $s/joint_plate.py kneeplate carry1 kneetest --titles Carrier Slide --size 344
$p $s/body_motion.py kneetest kneesweep --level 1 --video
$p $s/body_report.py kneesweep
$p $s/history.py publish kneereview kneesweep --before nt1 --gate
```

On Orla-E use `THRUM_SCULPT_SET=E`, replace `nt1` with `et1` and choose different study and plate names. The master labels are per actor. The study index is shared. The close-ups use the live diagonal for clay and fixed triangles for strain. A colour change can reveal an important difference in triangles that occupy similar positions.
