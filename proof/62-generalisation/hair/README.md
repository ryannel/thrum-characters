# Hair at the nape

[Profile comparison from the first short-cut trial](../diagnostics/nape-showcase.jpg) · [Final end spacing](released.png) · [Full views](whole-path.png) · [Seven camera records](regions-final.json)

The large ledge behind Arun's ear came from a shell that continued below the last roots at nearly the full depth of the hair above. A second problem became easier to see after fitting that shell. Different locks ended in the same little patch, giving the bottom of the haircut a hard point. The final change is most visible at −117° and 180°. At +88° a few ends still sit together. The side profile has a continuous taper, with the wave and height of the top intact.

## What makes the cut eligible

The generator measures the profile masks at both ears. It needs a visible channel below the ear and actual hair behind it on each side. It also checks the length of the free fall below the last rear roots, the breadth of the low ends, and the change in depth from crown to nape. Ear height supplies the length scale. The surface fit follows the skull and neck and stops at intervening clothing. A return under the hair can relax only where neighbouring guides support a downward fall.

Two exposed ears alone do not trigger a cut. Gathered styles, long side curtains, a missing or cropped view, thin layers and an existing taper are controls. The spacing pass leaves measured paths, separate flyaways, curling ends, real locks that already run together and sparse areas alone. See [eligibility and fall tests](../../../tests/test_hair_nape.py) and [master and outfit tests](../../../tests/test_hair_drape.py).

## Following actual hairs

This is an isolated development comparison on the same head, with the nape already seated. Each row compares to the version without end spacing. A distance is measured to the same hair's earlier polyline. Samples with different indices can occupy the same position along a curve.

| Trial | Guides moving over 1 mm above ear height | Fibres moving over 1 mm there | Outcome |
| --- | ---: | ---: | --- |
| [Resample the entire path](resampled.json) | 123 | Unscored | Shortening changed lock membership higher up the head. |
| [Shorten near the tip](local.json) | 113 | Unscored | Grouping still changed. |
| [Group before the cut](group-shaft.json) | 0 | 4,578 | Children still borrowed the new path lengths when choosing neighbours. Maximum deviation reached 19.85 mm. |
| [Place children from the original growth](shaft.json) | 0 | 4 | Some short children inherited the full cut of a longer guide. |
| [Stop the cut at the low roots](hem.json) | 0 | 0 | End clustering worsened at all three radii. Peak counts rose from 145, 568, 1,187 to 171, 780, 1,636. |
| [Fade by individual reach](eased-hem.json) | 0 | 0 | Accepted. Peak counts fell to 137, 552, 1,174. |

The last comparison follows **62,547 individual shafts**, with 64 samples along each. All 54,264 reaching above the ear stayed on the same upper paths, in both directions. All 548 traced fibres were unchanged. Of 9,796 initially low ends, 4,551 moved over 1 mm. The three radii are half, one and one and a half times the 3.10 mm median root spacing. The guide pass selected 377 of the 2,600 guides. Of these, 376 moved more than 0.001 mm. The largest trim was 13.53 mm. The local probe in the JSON is a development measurement only.

The [rear camera](regions-final.json) at 1,320 px, Capture light, level 0 and wind 0.42 had 59,110 upper-half pixels differing by more than ten mean RGB code values after the first resampling trial. Grouping before trimming reduced that count to 44,905. The accepted version had 829. A stationary upper path does not guarantee identical pixels. Cards, occlusion and wind can still affect the render. The [comparison from the intervening live haircut](integrated.json) starts at the *resampled* trial, so it includes restoring the upper hairs disturbed there.

In the [wind test](arun-released-air.json), the viewer provided 461 consecutive Reel poses at 24 Hz, level 0 and wind 0.42. Replaying all shafts and cards against the mesh gave no sampled contacts. Maximum attachment error was 0.000102 mm. This covers the recorded frames. The check cannot exclude every crossing between samples or every wind setting.

The generator retains the pre-trim samples only for affected guides. A [clean refit](refit.log) reproduced the public files and both saved guide archives byte for byte. Brushing an individual guide supersedes its older cut history. A clothing refit can still start from the preserved master.

## Reproduce the comparison

Use two saved generations with identical root bindings. Supply the actual public hair folders for the shaft check. Save each viewer run in its own folder before replacing anything. Run these commands from the project root in the project environment.

```sh
actor=arun
before=.cache/earlier
after=.
python scripts/inspect_nape.py "$before/exports/$actor/hair" "$after/exports/$actor/hair" \
  --fibres "$before/web/public/characters/$actor/hair" "$after/web/public/characters/$actor/hair" \
  --out .cache/nape-comparison.json
python scripts/hair_transmission.py "$actor" --url http://127.0.0.1:5189/ \
  --characters "$after/web/public/characters" --modes all --wind .42 \
  --angles 0 -.16 -1.54 -2.04 3.14159 1.54 .16 --lens 110 --size 1320 --out .cache/nape-after
python scripts/hair_playback.py "$actor" --url http://127.0.0.1:5189/ --work "$after" \
  --levels 0 --wind .42 --fps 24 --strict --fibres --out .cache/nape-air.json
```

[Contact sheets](details.py) require the same bare render and camera. Keep the two full reconstructions in the main gallery for the broader comparison, which includes changes to the head itself.
