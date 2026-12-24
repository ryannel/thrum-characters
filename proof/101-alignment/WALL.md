# Which side of the lip moved?

A side view exposed a wafer-thin lower lip, too little upper enamel and air between the incisors and the lower lip in the smile. The [opening fit](TRAVEL.md) had increased overlap while pulling the corners deep into the cheeks. Two additions now test the skin behind a visible contour.

[Inspect the wall](http://127.0.0.1:5301/?study=seeoralshape&case=smile%2Ffull) · [profile comparison](http://127.0.0.1:5301/?study=seeguidews5&case=smile%2Fleft) · [front vowel](http://127.0.0.1:5301/?study=seeguidews5&case=aa%2Ffront)

## What is measured

The first hit along the inward neutral normal links a skin point to a triangle on the oral lining. Keep the same barycentric weights in every state, including in-betweens. A usable column measures 1.5 to 16 mm at rest. The neutral Nessa master gives 235 of 240 hits or 223 unique stations out of 228 after merging the shared midline. Unknown sites remain dark. A known vertex and a known neutral material point index every reading. The report compares shared outer vertex IDs. Inspect changes to the neutral wall as a separate cause if the task changes the neutral asset. Glitches in the correspondence can also appear as a reversal.

Signed thickness is the component of the material vector along the current local outward normal. The area ratio is the change in the magnitude of the cross product of the two parametric derivatives. Multiply relative thickness by area ratio for a volume **proxy**. It is local and can be biased by curvature, shear, template density and through-wall variation. It cannot certify tissue mass, anatomical accuracy or a collision-free mouth. Test on a synthetic slab with known thickness, shear-free expansion, reversal, rigid motion, missed intersections and an imposed jaw-like obstacle before trusting the plots.

A case has two perpendicular sections of the evaluated cage through the incisors (sagittal, 1.8 mm off centre) and across the dental arch (2 mm above the neutral seam). The grid spacing is 5 mm. The coloured lines in plan are the wet and outer lip loops, projected onto the section for orientation. The right panel follows the subdivision limit approximation of the same cage. Rows 4 to 9 of the lip atlas on each half run from the centre of the upper lip to the corner to the lower lip. Red shows a decrease, blue an increase, pale a ratio of one. Numbers are signed median changes. Errors in the desk are median positive thinning, absolute local volume change, positive area growth and counts of sign reversals. Percentage point alert and comparison budgets are engineering heuristics. The sweep measures all pairs at 25%, 50%, 75%, plus endpoints. It draws one plate per endpoint and one per pair at its worst measured tenth-percentile thinning or reversal. Select other phases for numbers. The [contact suite](RESOLUTION.md) separately covers true evaluated meshes.

## How the diagnostic changed the build

[Disney’s corrective lip reconstruction](https://studios.disneyresearch.com/2016/11/11/corrective-3d-reconstruction-of-lips-from-monocular-video/) couples inner and outer contours with a gradient-domain correction. Here each iteration uses the observed opening from [the cached cameras](ORAL.md), a thickness load from the changing area, radial section vectors in a turning arch frame, section curvature and bounded triangle stretches on both diagonals. Smooth displacements across the connected tissue. The jaw stays an editable driver. To shift its opening, first find crossing pairs at the new drive, take separating directions on the prior clear geometry, subtract the prescribed relative motion, and solve for the missing skin displacement. A moving tooth can require a strictly positive displacement. This preconditioning is distinct from the ordinary clearance solve, which requires a clear starting pose.

Use the last verified iteration of symmetric shared settings across the two sides. The extra linear constraints and strain limits have residuals. Treat them as soft. The contact tester uses actual triangles. Each result gets its own named corrective, recipes and provenance in an unused directory. No hidden vertex repair or discarded frames. The amplitude 0.085 is a **development intervention** on an earlier smile value of 0.206. It is not a measured facial parameter or a frozen rule for the cast.

| Nessa smile | Earlier median | Trial median |
| --- | ---: | ---: |
| Upper thickness | 2.92 mm | 4.70 mm |
| Lower thickness | 3.39 mm | 4.38 mm |
| Corner thickness | 2.09 mm | 2.81 mm |
| Upper volume proxy | 0.49 | 0.94 |
| Lower volume proxy | 0.79 | 0.99 |
| Corner volume proxy | 1.53 | 1.37 |
| Corner area | 2.89× | 2.00× |

The 91-state comparison improved 264 of 1,092 readings, kept 810 stable and worsened 18. Fifteen regressions were area growth of the upper lip. No reversals. Both sweeps took about 12.3 s on the local machine. This is correlated evidence about a mechanical fault on one character. Reopening `wallsoft5`, `bulktest1` and `bulkcheck2` gave identical evaluated positions (maximum difference 0.0 mm) on smile and aa at levels 0, 1 and 2. All 209 cage cases cleared on the latter in 36.6 s. The first scripted replay cleared 209 each at levels one and two in 79.54 and 180.68 s. These sweeps do not substitute for checking higher levels and motion between frames.

The appearance verdict is mixed. Against `guide12` the independent 12-view oral report for the trial (`guidews5`) had 80 improvements, 101 regressions, 282 stable readings and 136 unknowns. Projected tongue in the smile dropped from 65 to 8 mm² in front and 146 to 64 mm² at right 45°, where the photographic estimate was zero. In front the lower enamel occupied 84 mm² versus a weak 22 mm² estimate. Left profile upper enamel **fell** from 164 to 151 mm² against 249 mm² estimated. Unfamiliar 72° clay still shows daylight through the gap. Enlarging visible openings or maximising tissue thickness alone cannot solve the shape.

## Failure ledger

* One thickness-only correction (`wallsoft1`, 36.27 s) thickened the lips and inflated the corners. Adding section curvature (`wallsoft2`, 42.83 s) left an obvious gap. An early rigid dental adjustment with abrupt falloff (`socketarch1`) created 32 skin intersections at rest. A broader deformation cleared the endpoints. Following it with pressure (`wallsoft3`, 40.88 s) failed the photo tradeoff.
* `wallsoft4` (0.154 jaw, 37.96 s) cleared 209 cage cases. The new drive in `wallsoft5` (41.90 s) initially intersected the teeth at 112 triangle pairs, then 12, then zero. Its cage sweep cleared 209 cases in 37.15 s. The formal replay `bulktest1` took 42.22 s. Check the original clay at `.cache/review101/mc5pair.jpg`.
* An earlier half-rigid dental fit had six crossings at mid-transition from oo to smile. `wallsoft6` (49.01 s) used a broad socket shift, almost the same drive and stronger photo guidance. Left upper enamel Dice rose to 0.77 but frontal open-vowel lower enamel Dice fell to 0.33 and four skin-tooth crossings reappeared in that same transition. Reject it. All the missing pairings of aa and smile in the performance sweep now participate in the fitter's cut loop. `bulkcheck2` replayed this expanded check on the unshifted asset. All experiments here reuse cached inputs. No provider or GPU cost.

## Replay

From the repository root with the [study environment](README.md) and private Nessa cache. Use empty output names.

```sh
p=.venv/bin/python
s=proof/101-alignment
$p -m unittest tests/test_sliding_contact.py tests/test_labial_shell.py
$p $s/bulk.py bound1 trialwall
$p $s/oral_shape.py bound1 oldwall --sweep
$p $s/oral_shape.py trialwall newwall --sweep
$p $s/history.py publish wallcomparison newwall --before oldwall
$p $s/mouth.py trialwall newphoto --actions smile aa
$p $s/history.py publish wallphoto newphoto --before guide12
for i in 0 1 2
do
  $p proof/100-cast/articulation100.py --label trialwall --level "$i" --extra
done
```

Keep the separate before report on the exact starting master for attribution. `guide12` uses the earlier opening master, before subsequent eye, skin and body changes. Match evaluated positions when checking exact replay. Compare against new fixed-camera reports side by side and keep the photographic and mechanical verdicts distinct.
