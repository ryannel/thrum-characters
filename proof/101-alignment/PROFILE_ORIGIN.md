# Which profile errors survive a different camera?

24 December 2026. **The lip immediately above the visible upper row protrudes too far in the latest sculpt.** It happens on both sides of the smile and on the available bite profile. This error survives five camera trials and two subdivision levels on the same saved master. [Compare the fixed poses](http://127.0.0.1:5301/?study=nose2&case=smile%2Fleft) or [inspect the measured separation](http://127.0.0.1:5301/?study=nose2&case=smile%2Fleft&plate=detail). All estimates are in the image plane at nominal capture scale. Do not apply these differences as a 3D translation.

## How to separate the causes

1. Reopen the archived file. Verify the SHA and registration. Extend each photographic crop upward by 41.6 nominal mm and check its overlap with the original pixels. Keep every mouth and expression fixed while changing projection.
2. Keep the recorded lenses. Also project the same geometry with both sets of [shared cameras](SHARED.md) after one global similarity fit to the neutral head. The `neutral` set excluded the mouth in its original calibration. The `shared` set included smile gap constraints there. Finally, adjust each camera independently from two starts, `individual` from the historical camera and `combined` from the joint solution. Use only a symmetric upper-head boundary error and observed neutral pupils for these adjustments. Preserve the focal length in pixels. Carry one camera to every expression in a bearing. The independent left adjustment hit the 16° bound. None of these is a known camera.
3. [Measure the profile](../../pipeline/inspection/profile_span.py) without any tooth IDs. Define the leading upper enamel as a robust forward percentile of the **visible** upper row. Find its top level near that edge. Measure how far the silhouette above it extends forward, in a band from 5 mm above to 1 mm below that level. Stress the reference with three upper masks, percentiles 97.5/98.5/99.5 and reaches 4/5/6 mm. Run all nine geometric settings on the actual visible material from the full opaque rig. Require complete sampling. Whole-frame translations drop out. An anterior crest higher on the lip can be outside this band. An altered crown height or occluder can change where the band samples even an unchanged lip.
4. Save the original photos and each same-frame render on one plate. In the detail plate only, centre each crop on its own lip to make the separation easier to compare. The expanded `variants.jpg` includes the nose. `placement.json` includes the cameras, per-view residuals and every measurement. The desk stores overlap loss as one minus Dice and the ID loss as one minus recall of the proposed first three teeth on each side.

## What moved and what did not

| Profile | Photo and full range | Prior lens | Neutral set | Shared set | Independent | Joint start |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Smile left | 3.40 (2.38–4.12) | 5.70 | 8.45 | 7.77 | 7.92 | 7.61 |
| Smile right | 3.67 (2.69–4.50) | 6.49 | 6.97 | 6.81 | 5.85 | 6.80 |
| Bite left | 3.72 (2.69–4.57) | 7.59 | 9.21 | 8.73 | 8.09 | 7.61 |

`teeth2` at subdivision 2. At either resolution the smallest readings over all camera and band trials were 4.48, 4.73 and 6.72. Even the widest reference ranges end below those figures. The margins on the two smiles are small. This is a finite sensitivity test. It excludes neither another calibration nor a systematic segmentation error. A previous master (`rimclean1`) overlaps the photographic ranges on some smile camera trials but misses the bite on all of them. A better per-tooth score in the [sculpt study](DENTAL.md) did not protect this measurement.

The nose provides an additional landmark. In the left bite the nose-to-visible-tooth distances are 21.86 in the photo and 20.87 with the old lens, while nose-to-lip reads 18.13 and 13.28. A poor tooth number cannot explain that pattern. In the right smile the independent camera gives 16.63 nose-to-lip against 16.64, yet 22.48 nose-to-tooth against 20.30. The same apparent excess can involve different errors. Do not move every incisor forward or every lip backwards.

At level one the average symmetric upper-head error improved from 8.20 to 5.80 px in the independent fit. In the left smile the proposed visible crown recall rose from 1.5% to 34.3%, while total visible upper overlap dropped from 85.7% to 61.2%. Record a conflict. The apparent ID improvement is neither proof of an accurate lens nor evidence that a different generated sheet is necessary. For the next test use a landmark independent of the enamel boundary and compare the neutral and active silhouettes in the same frame.

## Offline replay

Use the [study environment](README.md#reproduce-the-first-comparison), the fixed [pupil registration](PUPILS.md), the [shared camera receipt](SHARED.md) and fresh output IDs. `commonfix1` reproduces `cameraone4` for the smile and neutral. Keep the private binaries and photographs local.

```sh
$p -m unittest tests/test_profile_span.py
$p $s/profile_origin.py origin2
$p $s/profile_origin.py origin3 --level 2
$p $s/history.py publish nose2 origin3 --before origin2
$p $s/desk_check.py deskprofile2 --study nose2 --sample smile/left
$p $s/profile_origin.py origin4 --master rimclean1 --gate
```

30.89, 34.41 and 30.28 s for the three builds. `--gate` returns 2 if a complete comparison is missing or any pair of measured bands is disjoint. The expected hold was observed. In the resolution comparison the desk flagged eight regressions and one improvement among 240 rows. Reviewed the plates and desktop and small-screen desk after reload. Local replay cost $0. No new identities, images, licences or GPU jobs.
