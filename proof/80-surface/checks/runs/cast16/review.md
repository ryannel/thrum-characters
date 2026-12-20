# Ten-view sculpt review

Five separate captures used the same saved recipe, each with its own single source sheet and ten calibrated cameras. Inspection used the **joined sculpt** in the [private viewer](http://127.0.0.1:5204/compare/?view=front&joined=), all ten cameras per person. The sculpt is rendered from triangles. The viewer’s map, clay and depth choices never change the captured image or fitted surface. The five exports are being reviewed. None has passed all of the fixed pixel requirements. No texture, animation, or earlier layered preview is evidence for these sculpts.

The [complete measurements](final/per-view.csv) and [input and output identities](final/exports.json) bind every comparison to a mesh. [Cross-sections](sections) use a 62.5 mm model pupil span. The source here is the front cell of the hairless turnaround. It differs from the original full portrait. Bridge width uses the same half-relief construction 19 mm down with endpoints at ±21 mm. Side errors give the median outward displacement of the profile in a projected height range, positive for over-projection. All measurements are model mm. Anatomical terms select regions in this report only.

| Person and export | Bridge reference → clay | Left / right bridge error | Left / right tip error |
| --- | ---: | ---: | ---: |
| Orla `876f0664e764a8be` | 18.8 → 19.6 | +3.6 / +4.0 | +1.9 / +2.8 |
| Arun `f9ed5afa60624ec4` | 24.2 → 22.0 | +4.4 / +3.4 | +1.3 / +1.6 |
| Mara `462c75577391fae2` | 19.6 → 20.2 | +2.2 / +2.9 | +0.5 / +2.0 |
| Ivar `04f7bf9a7e8b87ef` | 19.6 → 20.4 | +4.2 / +2.6 | +2.4 / +1.5 |
| Ren `8e0b706f18777ec7` | 18.6 → 18.6 | +2.7 / +2.2 | +1.5 / +2.4 |

## What I saw in the viewer

- **Orla** has distinct lids and a single visible ear on each profile. The lower rim has an extra crease on the left oblique. Rough folds behind both lobes, angular edges from the rear and a small extra edge to image left from above need attention. Both side views show excessive forward projection, even though the bridge width is close from the front.
- **Arun** retains the individual lids, lips and creases from the front. Local change in normal direction has a relative amplitude of 0.82 at each lid and 0.86 around the lips, with directional agreement of 0.94 and 0.95 respectively. The tip is weaker at 0.66 and 0.78. Some cheek relief looks too rough. One lower rim looks sliced flat when seen from the left and rear. There is a second line close to the right rim and crinkling at the rear joins. The upper corners look sharp from above. The underside has a different mouth curve and a visible base.
- **Mara** has a continuous oblique cheek and recognisable broad nose. Shadows around the lower lids are deep. The lobes look angular on both rear obliques. One thin line follows the upper rim in profile. The crown shows a tapered wedge on either side. The underside preserves open nostrils with a prominent inferred closure and a different expression around the eyes.
- **Ivar** retains the fine horizontal forehead lines and deeper vertical creases. The brow and nasolabial folds look stronger than the photo. The left profile has a largely matching contour but there is a narrow extra fold along the rim on both sides. A transition runs across the nape into the base. Both top-down projections of the ears look pointed. The underside has the largest visible closure and a weaker nostril opening.
- **Ren** was reserved from tuning this ten-view recipe. Front normal directions at the eyes, nostrils and mouth agree closely. The left profile reveals a thin parallel rim. Both rear obliques show angular joins and the rear lobes look pinched. The crown repeats the same pointed tips. The right oblique has a continuous cheek and jaw. The high-contrast cut visible underneath is the attachment disk. Any further work informed by these observations must distinguish the frozen result from later development.

## The disagreement under Arun’s ear

At column 617 of the rear camera the connected foreground run ends on row 1549. The export ends on row 1474. [The interval check](arun-rear-ray.json) traverses all projected pixel crossings for depths from −250 to +250 mm on the ray at (617, 1549). The camera facing the subject needs at least 53.74 mm. Left ¾ allows at most 23.16 mm. These two intervals cannot overlap with this calibration. The top and bottom also disagree on this ray. An inconsistent outline does not explain the straight line in the clay. The solver must still form a plausible continuous surface. The missed pixel stays in the score.

[Area reports](area) count physical area once even when many cameras see it, including an explicit group for surfaces with no valid measurement. The attachment is removable and inferred. It remains visible and measured when comparing the entire closed GLB, including the underside.

## Reproduce the ray check

```sh
THRUM_OFFLINE=1 .venv/bin/python proof/80-surface/ray_witness.py arun rear 617 1549 --tag cast16 --out proof/80-surface/checks/runs/cast16/arun-rear-ray.json
```
