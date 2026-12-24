# Nessa · eyes under changed lighting and gaze

24 December 2026. A separate local experiment after [the detail study](DETAIL.md). No network, new renders from providers or additional GPU charges.

## Question

The invented standard iris seemed too small in the clay likeness. The open eye also appears to hover at the outer corner. The [Disney eyelid reconstruction work](https://la.disneyresearch.com/publication/eyelidreconstruction/) motivates comparing changes in visible skin with hidden geometry. The [lightweight eyelid study](https://doi.org/10.1145/3680528.3687583) motivates separating the globe contact constraint from pose-dependent deformation. We used no models or samples from either paper.

Measure the physical iris and pupil in both locked front images at the fitted 62.418 mm inter-ocular scale. This entire scale depends on the provisional 1.71 m character height. Search radial brightness steps on exposed arcs, reject weak support and allow small changes to the initial circle centre. Fit the median radius across accepted eyes. Require at least two measurements with sub-0.19 mm median residual, over 68 percent support and no more than 0.51 mm spread in the accepted radii. Pupil size is lighting dependent. This gives a neutral art setting. It does not calibrate dilation.

Use the same eyes, topology and edit bones. Keep the posterior shell. Build a shallow optical surface inside the tested envelope. Reduce the engraved rim, add a small clear coat and roll the existing conjunctival lining round the ellipsoid. The exposed margin gets a shallow curved section. The neutral edit decays to zero at full closure. Downward gaze adds part of a blink independently of the rotations of the eyeballs. The blink interval suppresses the gaze contribution.

## Trials

* `fibres` had 11.24 mm irises, 4.24 mm pupils and nearly stationary lids on a 12° downward gaze. Rotating the eyes alone leaves about 195.5 mm² of one globe visible against 201.2 at rest at subdivision 2.
* The initial unguarded lining proposal inverted a coarse triangle (minimum projected area ratio about −0.59). Local fitting and a limited step retained minimum ratios 0.458 on the cage and 0.574 on the limit. The resulting `orbitone` still had a dark lateral corner. A depth jump across an image edge is not a measure of physical separation. Increasing globe volume without support would spend the clearance during a blink.
* `focus` and `tracked` both had a contact on one diagonal gaze at the cage. `axis` passed the combined gaze poses but the separate full eyeLookUp controls each produced seven pairs at level 0. The upward motion sweep cleared at 0.85 and failed at 0.9. Freeze 0.8 for an additional margin.
* `ease` uses 12.271 mm irises and 2.908 mm pupils. The two master edits took 2.93 and 2.02 s. On the same eye the exposed area is 197.1 mm² at rest and 163.9 looking down. The visible pupil travels 2.59 mm downward. Full occlusion at every closed sample. All 28 gaze/blink combinations and 66 separate controls and poses cleared the existing face-region triangle tests at each of five levels, including the cage. These two suites take about 114 and 388 s in total respectively on this Mac, with some overlap with other jobs. The crown and gingiva test excludes intentional insertion. Combinations outside the exercise remain unproven. Visible lateral shadow persists under reversed light. Upper lid lift, the tear film and the shape of the lacrimal caruncle need more work. This is diagnostic neutral clay.
* The five-subject development check applies the same two-image detector to original photographs and independently rendered atlas cells. Scale each to the same assumed 62.418 mm eye span for comparison. Orla, Mara, Ren, Arun and Ivar gave iris radii of 6.19, 5.74, 5.86, 6.24 and 5.62 mm. All five returned pupils too. Arun's first pair has strong reflections, so the exact pupil is uncertain. Individual times 0.39 to 0.64 s. The detector, quality thresholds, source adapter and nominal normalization are frozen before Sanaa and Lev. This test concerns optical boundaries alone. It does not establish animated transfer.

## Offline replay

Use the [master setup](PORTRAIT.md) and [detail prerequisites](DETAIL.md). Run from the repository root with the approved private files.

```sh
export THRUM_OFFLINE=1 HF_HUB_OFFLINE=1 THRUM_SCULPT_SET=nessa
export PYTHONPATH="$PWD/pipeline:$PWD/proof/98-sculpt"
p=.venv/bin/python
s=proof/100-cast
$p $s/build100.py eyes eyecheck --run
$p $s/eye_transfer.py dev
$p $s/eye_transfer.py test
$p proof/98-sculpt/atelier.py --label ease --part eye --size 795 --samples 29 --level 4 --light 57 --tag eyeb57
$p proof/98-sculpt/atelier.py --label ease --part eye --size 775 --samples 22 --level 4 --light -62 --tag eyea62
$p proof/98-sculpt/atelier.py --label ease --part face --size 795 --samples 29 --level 4 --light 57 --tag faceb57 --source balanced --camera-key front
$p -m unittest tests/test_cast_optics.py
```

Review `.cache/sculpt98/nessa/ease/{iris,glance4,exercise4}.jpg`, the relights in that folder and `.cache/take100/review/optics`. The private Blender file reopens with all four original detail maps packed.


## Held-out result

At 9d85830, the unchanged four-eye detector returned 5.29 mm iris and 1.63 mm pupil radii on Sanaa, 5.66 and 1.24 mm on Lev. Both exposures supplied measurements (338 and 688 pixels across the eyes for Sanaa, 257 and 525 for Lev). Timings were 0.44 and 0.34 s. I inspected both boundaries on all eight eyes. They follow the exposed left and right arcs, including the two darker irises. The reflection over Sanaa's pupil is a source of uncertainty. The numbers are normalized to the development eye span for comparison. No physical scale was observed.
