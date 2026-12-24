# Can we add cameras without losing the first likeness?

24 December 2026. **Keep the earlier measurements, leave hidden depth free and check other views before accepting the first change.** A front projection can match with the wrong depth. The strict sequence won on Nessa's smile, the simultaneous solve won across expressions. All are development observations of one fictional adult. No new spend or held inputs. Continue to use the [shared sculpt](DENTAL.md) as the motion prior.

[Individual measurements](http://127.0.0.1:5301/?study=seeordered2&case=smile%2Ffront&region=UL1&metric=overlap) · [Whole mouth](http://127.0.0.1:5301/?study=seeordall2&case=aa%2Ffront) · [Other expressions included](http://127.0.0.1:5301/?study=seemultiseq1&case=ee%2Ffront). Private plates `.cache/review101/{ordered2,multiseq1}/stages.jpg`, `ordercompare.jpg` and `orderaside.jpg`. See the side gap, square low smile and missing lower teeth in EE.

## What was protected

A single editable field on 28 individual teeth and gingiva, transported by the actual jaw. [View](../../pipeline/harness/dental_sequence.py) projects through the same skin, tongue and gums as the baseline. Compare only the first visible surface. Retain the [fixed assignments](CROWNS.md), including occlusions. The objective uses weight 1 per named crown, 2 for enamel and 1.4 per arch. Pooled masks need 14 mm² core and 0.68 mirror agreement. The error is one minus Dice. A disappearing measurement invalidates the run. [Ceilings](../../pipeline/harness/view_lock.py) are per feature with zero loss by default. If testing positive margins, they attach to the best earlier measurement, never to the last update.

In [the sequential solve](../../pipeline/harness/retained_rays.py), the active view proposes a 3D change. Previously visible contour vertices can still move in the null space of the earlier camera projection. Hidden areas are free. The first update also uses remaining camera rows at 0.44 weight and protects the aggregate *starting* score of each future view. Thus the default run is informed by the whole set from the start. Each accepted camera then gains stricter per-feature protection for subsequent stages. Every candidate gets re-rasterized. For a conflict, trace lost pixels to triangles, soften the proposed update within 4.2 mm and retry. Enforce the differential limit and test articulation again. A rejection or no step stays visible in the history. No camera moved. These checks cover measured screen support only. No claims of exactly matching every pixel, thickness, hidden roots, or the whole expression.

| Weighted visible support at level zero | Initial | Final |
|---|---:|---:|
| Smile front | .7406 | .8175 |
| Right 45° | .5998 | .6073 |
| Left profile | .7439 | .8330 |
| Right profile | .6587 | .7174 |
| Low | .7252 | .7262 |

`ordered2` took 59.94 s. All 36 locked readings met their cutoffs on reload. Most improvement came during the first step. The low camera barely moved. The separate 209-state sweeps after reopening at levels 0, 1, 2 all cleared at 22.61, 85.06, 178.42 s. These are sampled poses, not continuous collision certificates. The 8-observation sequence `multiseq1` took 109.55 s. It caught six contacts at partial jawForward 0.66 on the first attempt, added that state, reran and cleared the cage probes. All 63 locked measurements survived reopening.

## Test at another resolution and across expressions

Mean individual crown Dice after loading at subdivision one. Counts are tooth × view observations. The same tooth can appear in several views. No per-arch or pooled terms in this table.

| Method | Smile (24) | AA (2) | Bite (41) | EE (6) | Labial (11) | All (84) |
|---|---:|---:|---:|---:|---:|---:|
| `rimclean1` | .7226 | .4994 | .6024 | .6308 | .6697 | .6452 |
| Simultaneous `teeth2` | .7553 | .6793 | .6587 | .6474 | .6963 | .6909 |
| Five-view smile `ordered2` | .7779 | .5082 | .6149 | .6189 | .6834 | .6682 |
| Four actions, eight observations `multiseq1` | .7378 | .6180 | .6146 | .6285 | .6729 | .6585 |

The five-view report contains 57 improvements and 15 regressions across all tracked metrics. The separate 24-image oral report has 34 improvements and 14 regressions. None of the locked readings certifies another expression, another subdivision, or a different metric. Between the two ordered runs, adding controls for the other actions kept the change conservative and reduced general gains. Do not select a final identity from the smile alone.

## Failed controls

- Rejecting an entire update on any prior loss froze the solver after the first image (`seqhard1`). Using a penalty alone (`seqsoft1`) permitted 16 previous readings to regress by the final stage. Locking *every* vertex in a front image to its ray leaves almost no degrees of freedom after a second, nonparallel camera.
- Local rejection recovered a first-view score of .9022. The low view had already fallen from .7252 to .6621 before its turn. Moving it to second recovered only .677 and left 21 triangle pairs crossing midway from oo into smile. Changing order alone did not solve this. Use `--compare` to disable lookahead, installation and the retry with added motion probes.
- `ordered1` used the analytic jaw transform during acceptance. Two right-profile readings just missed after reopening, by about 0.00004. Coordinate rounding can flip which triangle wins a pixel. `ordered2` uses the evaluated Blender shape and driver for trial acceptance, then checks the saved file separately. Keep the two evaluations independent.

## Offline replay

Use [the environment](README.md#reproduce-the-first-comparison), [prepared slots](CROWNS.md) and [shared baseline](DENTAL.md). Pick new run names. All outputs stay local.

```sh
$p -m unittest tests/test_view_lock.py tests/test_crown_surface.py tests/test_crown_labels.py tests/test_crowns.py tests/test_tooth_depth.py
$p $s/sequence_fit.py rimclean1 hardtrial --compare --mode hard
$p $s/sequence_fit.py rimclean1 earlytrial --compare --steps smile_front smile_low smile_right45 smile_left smile_right
$p $s/sequence_fit.py rimclean1 ordered2 --slots slots2
$p $s/sequence_fit.py rimclean1 multiseq1 --slots slots2 --steps smile_front bite_front ee_front aa_front smile_left smile_right smile_right45 smile_low
$p $s/crown_review.py ordered2 orderedrep2 --slots slots2
$p $s/history.py publish seeordered2 orderedrep2 --before crownbase2
$p $s/mouth.py ordered2 orderedoral2 --actions smile aa bite ee labial
$p $s/history.py publish seeordall2 orderedoral2 --before smilebase1
$p $s/oral_plate.py ordercompare rimclean1 teeth1 ordered2 --titles Before Simultaneous Sequential --states smile/front smile/right45 smile/left smile/low --pixels 295
$p $s/oral_plate.py orderaside rimclean1 teeth1 ordered2 --titles Before Simultaneous Sequential --states aa/low aa/front ee/front bite/front --pixels 295 --light 62
for level in 0 1 2
do
  $p proof/100-cast/articulation100.py --label ordered2 --level "$level" --extra
done
```

Read `stages.json` (initial, updates, ceilings, measurements, collisions), `step*.npy` (material displacements in mm), `reopen.json` (independent test), then inspect the full master. Keep the failed iterations. Synthetic tests include projection through a moving jaw, missing readings, cumulative error, rejection, crossing rays and invalid inputs.
