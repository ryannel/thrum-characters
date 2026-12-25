# Follow the light path between two lips

25 December 2026. **In the reopened `occlude5` trial, none of 2,272 camera, state and resolution combinations revealed the teeth, gum or tongue at prescribed closure.** These are correlated samples on one developing character. They cannot establish an airtight seal, realistic contact pressure or transfer. Retain the [earlier image and motion objections](RESPONSE.md). See the [common close-up](../../.cache/review107/closure2/oblique.png) and [editable master](../../.cache/sculpt98/nessa/occlude5/Nessa.blend).

| Rig | Original angles, out of 432 | Shifted and wider, out of 880 | Worst exposed area on the wider grid, level two at rest |
| --- | ---: | ---: | ---: |
| `corneas2` before the arch change | 0 | 0 | 0 |
| `occlude3` paired dental rows and soft response | 8 | 60 | 0.348 mm² |
| `occlude4` sagittal support | 0 | 32 | 0.105 mm² |
| `occlude5` oblique support | 0 | 0 | 0 |

All four cases contain the same underlying head. The older 432 views use a 0.06 mm step, 6 × 6 angles, four closed states and three resolutions. The wider 880 use a 0.05 mm step, 11 × 10 angles out to 68° yaw, down to −57° pitch and two smooth levels. The shifted pixel phase matters. The first comparison script re-centred the screen and changed the area. Keep the fractional optical centre when drawing and require the isolated view to reproduce its audit. The final confirmation `wide4` used 12 × 10 new bearings, pitches as low as −60.5°, another sensor phase and 0.044 mm sampling. It passed 960 more combinations. No photon, fluid or tissue simulation is implied.

## From diagnosis to an editable correction

* The first candidate `press1` tightened the upper and lower surfaces in 45 cuts. Each cut checks 181 sight directions and a bound on the physical separation. Clearing the three closed targets alone created intersections in 17 other cage states. Applying the global contact solver afterwards still left 11 failed cases across 1,632 after eight rounds (`soft10`, rejected).
* `press2` retains constraints from the other active controls while changing one corrective field driven by the existing closure curve. The requested gap of 0.63 mm is a linearised preference. The achieved maximum at rest on the smooth level is about 0.95 mm. The independent steep views still expose gum. Section depth and projected overlap are different quantities.
* [Cut the actual material patches at many yaws](../../pipeline/inspection/lip_channels.py). A linear triangle reaches a projected extremum at an endpoint of a cut. Store those endpoints as rows on material vertices. Check the widest apparent passage at each column from outside with a ray against the available oral mesh. Exclude apparent violations blocked by other skin. Plane constraints act only on verified passages. Retain clearance of the moving cage and repeat with a different station spacing phase. The fitting patch is local and can omit other occluders. Reopen the whole head for the score.
* The first pass of `shade1` found 406 active columns, then two, then zero on two shifted sweeps. The peak extra correction was about 0.36 mm. Median physical gap on 45 level-two rest sections fell from 0.49 to 0.42 mm. Its widest sampled projected gap changed from +0.183 to −0.158 mm. A projected overlap does not imply intersecting triangles. The lip-press pose still permits a 0.011 mm channel in one sagittal section, without an oral first hit in the views tested.
* Both revised shape archives cleared 544 approximated poses and 129 chords per resolution. Each installation reopened and checked 544 actual cage states. `occlude5` passed the 390 live take checks at three resolutions, the additional 432 and 394 pose banks at all three resolutions and the five 50-interval control sweeps. The final pressure field is driven by `Corrective wet lip roll`. Open expression targets in that rig have zero activation of this field. These are geometry tests. The GLB in [the previous study](RESPONSE.md) still contains `occlude3`.

## Offline replay

Use [the environment](README.md#offline-replay) and [the paired rig](RESPONSE.md#offline-replay). Outputs use exclusive directories. The two early candidates are diagnostic. Only run commands with unused output labels.

```sh
a=proof/101-alignment
b=proof/102-bearings
$p -m unittest tests/test_lip_channels.py tests/test_articulated_contact.py tests/test_mesh_cut.py tests/test_seal_visibility.py tests/test_tissue_gap.py
$p $s/pressure107.py press1
$p $s/clear107.py soft10 press1 --targets travel6 travel7 travel8 --rounds 8 --full --sweep --lock --margin .06 --gate  # rejected
$p $s/pressure107.py press2 --gap .63 --overlap .025 --guards
$p $s/bind107.py score6 --check press2 --targets travel6 travel7 travel8 --sweep
$p $s/master107.py occlude4 press2 --full --gate
$p $b/seal_angles.py archseal2 occlude4 --gate
$p $b/seal_slice.py archcut2 occlude3 occlude4
$p $s/oblique107.py wide1 occlude4 --gate  # rejected
$p $s/oblique107.py wide2 corneas2 occlude3
$p $s/channel107.py shade1
$p $s/bind107.py score7 --check shade1 --targets travel6 travel7 travel8 --sweep
$p $s/master107.py occlude5 shade1 --full --gate
$p $s/oblique107.py wide3 occlude5 --gate
$p $b/seal_angles.py archseal3 occlude5 --gate
$p $b/seal_slice.py archcut3 occlude3 occlude5
$p $s/leaks107.py closure2
$p $s/oblique107.py wide4 occlude5 --probe --step .044 --gate
$p $a/intervals.py occlude5 archcheck5 --levels 0 1 2 --gate
$p $b/roll_audit.py occlude5 archroll7 --gate
$p $b/roll_audit.py occlude5 archroll8 --interleave --gate
$p $b/sweep_path.py archpaths6 occlude5 rest/jawForward rest/jawLeft rest/jawRight rest/mouthFunnel rest/tongueOut --steps 50 --gate
$p $s/pressure107.py press3 --gap .63 --overlap .025 --guards
$p $s/channel107.py shade2 --src press3
cmp .cache/review107/press2/bind.npz .cache/review107/press3/bind.npz
cmp .cache/review107/shade1/bind.npz .cache/review107/shade2/bind.npz
```

19 tests passed. Both archive comparisons were byte identical. The initial local pressure fit took 7.2 s, attempted clearance 260 s and guarded fit 12.94 s. Oblique fit 9.61 s, repeat of both 9.96 and 8.76 s. The two motion estimates took 53 and 59 s. Installations 100 and 109 s. Wider angular checks took 104, 204, 104 and 115 s. Final original-angle test 105 s, sections 52 s and common close-up 28 s. Take verification 164 s and five control paths 357 s. See the JSON receipts in `.cache/review107`, `.cache/review102` and `.cache/review101` for per-view results. Offline private development work, no additional third-party assets, external services, GPU rental or fees.
