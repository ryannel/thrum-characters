# A closed mouth can still collide during movement

25 December 2026. Local experiment on Nessa. No generation or GPU rental. Start with [ROLL.md](ROLL.md). The first 432 motions and 552 closure images had passed. A second grid caught an incisor collision during the forward slide and a folded lip during funnel. Do not infer motion quality from endpoint agreement.

## Where the regressions came from

[Scan](path_probe.py) each archived master with the same 53 control values, then [remove one edit at a time](path_cause.py) in memory on the failed master. Identify the moving set with a full jaw opening. Use connected crowns and their order on each arch, keeping both soft tissue and the opposing gums in the test. Exclude insertion into the gum on the same jaw. Check a fixed triangulation of the oral region across the motion. Counts below are samples with at least one intersection.

| Master | Jaw forward | Funnel |
| --- | ---: | ---: |
| action6 and line2, each | 34 | 0 |
| vd8a, jointbase1 and teeth1, each | 0 | 0 |
| teeth2 | 11 | 0 |
| contour3 and liproll10, each | 11 | 13 |

The two dental variants are separate builds. On `liproll12`, 10 of 12 probes between .38 and .60 put the two upper central crowns through lower incisors. Removing the static dental fit cleared all ten. Removing the profile correction left all ten. The tooth fit altered the path clearance. There is no reason to infer an error in the original photographs from this failure.

On 14 funnel probes between .74 and 1, 12 had skin crossings within the upper lip. Removing only the profile correction cleared every one. Removing the dental edit left those crossings and added a problem at the gum. The endpoint had **zero** skin intersections but 6 of 456 upper-lip triangles pointed backwards relative to the same pose without the profile correction. The worst normal cosine was −0.9997. A section through a fold can pass all the way through itself. A rotated normal alone is ambiguous. Use the same gesture for comparison and inspect the path on either side.

## What changed in the editable master

* The [jaw search](path_fit.py) keeps the entire arch rigid. It adds a small opening to the original jaw glide and all its dependents including the tongue. Weight `4 g x (1−x) (1−open)²` vanishes at both ends of forward travel. Gains .002, .004, .006, .008 left 9, 3, 2, 0 failing probes. The first clear amount with 14% extra margin, .00912, cleared the swept test. At .455 the maximum vertex change was about 0.35 mm. At .48, 28 triangle pairs became zero. One section through the affected incisors went from overlap to 0.146 mm of clearance. This is a local reading, not the global minimum.
* A [pulse](../../pipeline/harness/travel_interval.py) preserving the extreme funnel removed the sampled intersections but left 10 suspect pairs on the final interval. At .985 two pairs still intersected. Reject. The unapproved extreme itself had inverted triangles. [Restore](../../pipeline/harness/differential_repair.py) gradients of the same gesture before the profile edit only where triangles collapse or reverse. Penalize absolute movement and abrupt boundaries. Evaluate each candidate with a smooth weight from the largest protected funnel value (.05477) to 1. The pre-edit surface is only a comparison for the active range. Disabling the profile correction while leaving the closure keys on introduces contacts near rest.
* Strength 1 left weak orientation at full funnel. Strength 4 changed the skin by at most 0.498 mm. Minimum cosine at full funnel rose to .781 and smallest area ratio from .149 to .520. All sampled active states passed .5 cosine and .30 area ratio as well as intersection checks. These are investigation limits, not anatomical standards.
* [Installation](path_master.py) writes a new Blender file. Use Blender's simple driver subset and remove the default curve mapping that snaps very small values. An earlier power expression failed the simple-driver check. The new file `.cache/sculpt98/nessa/travel1/Nessa.blend` reproduced all predicted positions after reload. Rest and all nine authored target meshes were preserved. The raw maximum funnel control was intentionally repaired. See `.cache/review102/sectionjaw1/crossings.png` and `audit.json`.

## Independent checks

The reopened cage, first and second subdivision each passed 432 original and 394 additional samples with the fixed and evaluated tessellations. Sweeping the two isolated controls on a finer 1% grid also returned **zero** contacts at 606 samples and **zero** flagged intervals out of 600 across all three levels. The interval test uses linear vertex motion between samples. These sweeps cannot certify all continuous nonlinear movements or arbitrary simultaneous actions. Neither an unobserved high funnel nor the precise jaw path has a matched motion reference here.

After reopening, all 552 closure views across the three subdivision levels passed. The second grid includes 36 steep off-axis cameras. The clip at `.cache/review101/livepose14/orbit.mp4` was byte-identical to `livepose12` (SHA-1 `d6d66a4e26e731e13b607a5f19dc154cb9d4d163`). Reviewed all 130 relit frames. The controlled repairs never activate in this performance. Gum exposure, lip silhouette, strain and insufficient surface detail remain open. The local viewer at `http://127.0.0.1:5301/?study=lipseal14&case=rest%2Flow_l2` loaded the comparison in Chromium. Inspect the new controls separately in the section plate and editor. No transfer claim.

## Offline replay

Use the [study environment](README.md) with the archived prerequisites from [ROLL.md](ROLL.md). Replace output names when rerunning. The first command after the tests returns 2 as expected and records all earlier failures. The pulse is an intentionally rejected diagnostic.

```sh
$p -m unittest tests/test_movement_guard.py
$p $s/path_probe.py arcorigin1 liproll10 contour3 teeth2 teeth1 jointbase1 vd8a line2 action6 --gate
$p $s/path_cause.py arcause1 liproll12
$p $s/path_fit.py liproll12 rollpath1 --pulse
$p $s/path_fit.py liproll12 rollpath5
$p $s/path_master.py travel1 rollpath5
$p $s/path_sheet.py sectionjaw1 liproll12 travel1
$p $s/roll_audit.py travel1 intertravel1 --interleave --gate
$p $s/roll_audit.py travel1 fulltravel1 --gate
$p $s/sweep_path.py through1 travel1 rest/jawForward rest/mouthFunnel --gate
for level in 0 1 2
do
  $p $s/seal_check.py round14l$level travel1 --level $level --all-states --stress --step .06 --gate
done
$p $s/seal_angles.py sidearc14 travel1 --gate
$p proof/101-alignment/passage.py travel1 livepose14 --level 2 --size 608
$p $s/seal_view.py travelclear1 travel1 round14l0 round14l1 round14l2 --movie livepose14
$p $s/seal_view.py sealed14 originalseal1 travelclear1 --summary
$p proof/101-alignment/history.py publish lipseal14 travelclear1 --before originalseal1
```

Seconds here with other experiments running. Scan 79.79, ablations 11.00, fit 21.58, installation 18.49, sections 11.13. Interleaved 21.01 / 88.21 / 217.48, original grid 29.75 / 102.77 / 244.32, sweep 295.14. First visibility grid 15.92 / 17.53 / 21.35. Oblique grid 105.34. Motion and lighting 151.98. Full offline Python suite ran 2,385 tests with two skips in 148.40 seconds.
