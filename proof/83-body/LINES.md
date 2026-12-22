# Which direction changes belong in the hollow?

[Face against Body only](http://127.0.0.1:5204/sculpt/?walk=965bb3f80ca1b9615831c480025da0bef7d480b316c0b006ab29b6547fe6783b&run=lines&mode=clay&before=1&versus=body&light=35&region=head&x=0.001776&y=-0.394886&z=6.5) · [Forehead dents](http://127.0.0.1:5204/sculpt/?walk=965bb3f80ca1b9615831c480025da0bef7d480b316c0b006ab29b6547fe6783b&run=lines&mode=clay&before=1&versus=split&light=35&region=head&x=0&y=-0.435&z=19) · [Lid](http://127.0.0.1:5204/sculpt/?walk=965bb3f80ca1b9615831c480025da0bef7d480b316c0b006ab29b6547fe6783b&run=lines&mode=clay&before=1&versus=body&light=35&region=head&x=-0.0250355&y=-0.397017&z=23) · [Finger](http://127.0.0.1:5204/sculpt/?walk=965bb3f80ca1b9615831c480025da0bef7d480b316c0b006ab29b6547fe6783b&run=lines&mode=clay&light=35&region=hand0&x=-0.38059&y=-0.07937&z=38) · [Other finger](http://127.0.0.1:5204/sculpt/?walk=965bb3f80ca1b9615831c480025da0bef7d480b316c0b006ab29b6547fe6783b&run=lines&mode=clay&light=35&region=hand0&x=-0.4085&y=-0.0861&z=38) · [Foot](http://127.0.0.1:5204/sculpt/?walk=965bb3f80ca1b9615831c480025da0bef7d480b316c0b006ab29b6547fe6783b&run=lines&mode=clay&before=1&versus=fixed&light=35&region=foot0&x=0.219&y=0.454&z=18) · [Quality](http://127.0.0.1:5204/sculpt/?walk=965bb3f80ca1b9615831c480025da0bef7d480b316c0b006ab29b6547fe6783b&run=lines&qa=c3800a0479cf20548f854ab8ffc1ff53960a88e8cb114fa0b0a35768b866559f&mode=clay&panel=quality&band=0&region=head&x=0.001776&y=-0.394886&z=6.5)

Use **Continuous folds** for the next depth experiment on Revised. It keeps most of the lid improvement from [Finer folds](EDGES.md) and avoids the systematic pits on the forehead. It still overstates a weak bend on a second finger and loses some repeatable changes. The line under the jaw is an inferred connection. The front stays open.

## A local confidence test

[Measure two rates of change](../../pipeline/depth/integration/lines.py) of the tight normal field, at two and seven crop samples from each point. Subtract them to cancel a constant gradient. Measure strength and coherence from a 2 × 2 structure tensor over a 17-pixel square. An isolated faint dot generally varies in more than one direction. A fine line persists along a preferred direction. Require complete sampling in the combined neighbourhood.

The [extra fit](h3_line_detail.py) follows a line when the square root of the largest eigenvalue rises from 0.25 to 0.60 equivalent degrees per sample and coherence rises from 0.45 to 0.75. Strong changes from 0.7 to 1.8 can qualify on their own. Use smooth ramps and the larger confidence. This changes where [the earlier solver](h3_edge_detail.py) adds midpoints and how much it can adjust them. It never blurs the inputs or reads the photograph's colour for this decision.

**Facing camera** also limits confidence by the cosine of the incidence angle from 0.6 to 0.95. This reduces the added vertices by more than half. It loses repeatable toe detail, particularly at Foot B. The median error there reaches 10.59° against 8.57° with Continuous folds. Reducing the subdivision threshold from 1.1 to 0.45 on Hand A also made the fourth line worse, from 1.22° to 1.64° against 0.10° in the raw wider prediction. These choices were explored on Orla.

| Reopened GLB | Added vertices | At 1 mm and 5° | Lower right lid | Median signed relief at 26 spots | Repeated bends within 2° | Quiet samples within 2° |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed outline | 0 | 66.27% | 41.96° | −0.06 µm | 3,254 | 229,003 |
| Finer folds | 325,333 | 66.34% | 38.15° | −5.80 µm | 4,278 | 229,977 |
| Facing camera | 114,960 | 66.28% | 40.11° | −0.06 µm | 3,455 | 228,579 |
| Continuous folds | 241,344 | 66.28% | 38.02° | −0.06 µm | 3,543 | 228,041 |

The wide estimate of the lid turn is 37.01°. The more permissive Finer folds still matches the most fine changes. Its 24 negative readings at 26 forehead spots have a strong colour bias. Continuous folds restores the original median and 17 near-zero negative readings. It preserves all 12,586 open-edge coordinates and every native outline pixel relative to Traced fold. The joint test retains all 624,446 original measurement positions. Adding the repeated mean as a third condition brings Continuous folds to 62.19%. No claim of recovered pores follows from the spot check.

## Test beyond selected knuckles

Open **Quality → Local detail**. In the five windows, use centres whose horizontal and vertical chords stay within the same reserved block. Subtract half the change across 12 samples from the change across six. Combine horizontal and vertical normal differences into one six-component vector. Use camera-space directions for all measurements, after the same fixed crop alignments. Convert component differences to small-angle degree equivalents. This is a local shape statistic, separate from the angle between two absolute normals.

The [test](h3_line_audit.py) finds 15,695 centres with at least 2° response on both maps, magnitude ratio between 0.5 and 2, and cosine of at least 0.8. Another 233,080 have both responses at or below 0.5°. Compare each mesh vector with the wider prediction. Include 34 missing Foot B samples as misses in counts. Medians use visible samples. All methods use the same positions. A single picture, closely related predictors and overlapping neighbourhoods make these development checks. They cannot establish true surface relief.

## Offline replay

Start with [the boundary comparison](EDGES.md). The shared fit now takes an optional confidence function. Replaying all three earlier controls changed their build identifiers but preserved identical GLB hashes and measurements. Compare the [surface records](line-fit.json), [repeated bends](line-checks.json) and [viewer registration](line-study.json). No new exposure, AI call, rental or cost.

```sh
THRUM_OFFLINE=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python proof/83-body/h3_line_review.py --check
THRUM_OFFLINE=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python proof/83-body/h3_line_audit.py --check
```
