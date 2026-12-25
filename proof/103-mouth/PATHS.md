# A correct endpoint does not guarantee a clear path

25 December 2026. **A passing 130-frame clip and 826 sampled poses still missed 12 failing intervals.** We reproduced the error upstream, added motion constraints and checked the reopened rig at the same times. The revised path cleared all five tested transitions at three resolutions. This result is limited to the tested paths, interpolation, surfaces and rig. The [visible side and wall errors](README.md) remain.

## Locate the contact

[The solver](aperture_fit.py) first computes the displacements at smile and open vowel. The pose channel drives those deltas linearly. On the first sparse stack, both poses were clear but their interpolation collided on 21, 15 and 15 of 63 affected samples at levels 0, 1 and 2. Most contacts involved the canines or the upper gum against skin. Add a second field per channel driven by `4t(1−t)`. It vanishes at both ends. Constraints on the deformed stencil move skin off the teeth. Keep all rigid parts, the tongue and every previously installed key. Inspect the new keys separately.

* `clear1` and `slip2` reached 2.118 mm peak path correction, maximum gradient 0.480 and 0.00142 mm maximum remaining margin shortfall. No crossings remained on the sparse sequence. Reloaded checks of 432 samples and 394 interleaved samples passed at each resolution (409.78 and 374.74 s). The moving-light, 130-frame clip at level 2 took 197.7 s and passed.
* At 50 intervals per transition a swept test on the reopened file took 228.24 s. At level 0, smile into AA hit UR4 at 62%, sad into smile reached UR1 and UL1 near 76–80%. Levels 1 and 2 encountered the upper front row around 70–78% of sad into smile. Some intervals crossed despite ending clear. See `.cache/review102/slipsweep1/audit.json`. The sweep linearly interpolates evaluated vertices **inside each interval**. Smaller intervals improve its approximation of nonlinear drivers.
* The denser clean stack stopped on the parent. [Record faulty inputs separately](aperture_paths.py). At 12 steps with extra 50-step sad and pursed transitions, the parent had 11 affected samples at level 0 and one at level 2. The pursed lips crossed the upper gum and canine on their way to a smile. The recording includes 295 affected samples plus rest and jawOpen. The recording took 28.47, 103.89 and 197.18 s by level. Verify the same rig, topology, stencils, controls and clean poses before using this record.

## Repair without moving endpoints

The first field left 14, 3 and 5 bad samples on the dense recording. The nearest clean time can have the lip already sliding away in another direction. Using adjacent clean positions to choose the separating axes gave conflicting directions, 1.59 mm shortage and a peak gradient of 1.74. Reject. Instead create a temporary [outward displacement](../../pipeline/harness/sampled_cut.py) of 0.70 mm at the affected lip triangles in the dental frame. Use this copy **only** to orient the separating plane. Compute the correction on the original positions. Subtract the current field at that time and project the new inequalities through the subdivision weights. Solving from scratch cleared contacts but stretched the surface too much. Refining only the residual gave a 0.629 mm peak additional change, gradient 0.236 and a remaining margin shortage of 0.00080 mm. All 295 affected samples cleared at each resolution.

`clear2` took 110.82 s. The two endpoint arrays were byte identical. The `slip3` install took 18.02 s. On 22 reopened checks the before-save versus after-load difference and change on all rigid parts and tongue were zero. Updating the surface normal affected the displacement modifier by at most 0.050 mm per component. The 130-frame [replay](../101-alignment/README.md) took 147.98 s and passed. View `.cache/review101/livepose16/orbit.mp4`. The open tongue still has an implausible central split. The mouth corner and cheek look angular on the turn. All 750 swept intervals (5 transitions × 50 × 3) passed in 346.37 s. All 432 regular samples and 394 interleaved samples passed at all three resolutions in 337.26 and 261.23 s respectively. No GPU or new observations, $0 additional spend.

## Replay

Use the [study setup](README.md) and original stack names or adjust `--stack`. Fresh output names are required. The first sweep intentionally exits 2. Running `aperture_stack.py focus2 --ticks 12 --paths sad/smile` also intentionally fails on the parent before saving a clean stack. The diagnostic recording is a separate input.

```sh
$p $b/roll_audit.py slip2 clearpass1a --gate
$p $b/roll_audit.py slip2 clearpass1b --interleave --gate
$p $a/passage.py slip2 livepose15 --level 2 --size 608
$p $b/sweep_path.py slipsweep1 slip2 rest/smile smile/aa sad/smile rest/aa --steps 50 --gate
$p $s/aperture_paths.py dense1 --paths sad/smile oo/smile
$p $s/aperture_fit.py clear2 --dense dense1
cmp .cache/review103/clear{1,2}/field.npy
$p $s/aperture_master.py slip3 clear2
$p $s/veto_probe.py obstruct1 travel1 slip3
$p $b/roll_audit.py slip3 clearpass2a --gate
$p $b/roll_audit.py slip3 clearpass2b --interleave --gate
$p $b/sweep_path.py slipsweep2 slip3 rest/smile smile/aa sad/smile rest/aa oo/smile --steps 50 --gate
$p $a/passage.py slip3 livepose16 --level 2 --size 608
```
