# Speech transitions

The red wedge at the side of the mouth includes the inside cheek. In a depth test, removing only the lining exposes tongue, teeth and sometimes the black background. The tongue, cheek and lower lip have separate controls. A continuous weight curve can still move a patch of the cheek most of the way across the opening between two frames.

[Matched frames](speech-timing.jpg) · [Cameras, inputs and image digests](speech-timing-frames.json) · [Per-interval results](speech-timing.json)

## Isolating motion from the mesh

I fixed each head, camera, light, public input and speech time. I varied the derived lining controls in a private viewer. The comparison uses intermediate rigs after the first improvements to the lip return and before a fresh fit. Every other control, including tongue motion, is identical for all 175 samples. The annotated version and the trial emitted identical control tracks. Orla and Arun have inferred speech. Ivar, Mara and Ren have captured vowel poses. No one has a measured continuous speech trajectory.

I sampled the Speech clip at 30 Hz for 5.8 s. The visibility check projects the moving mesh at 8 pixels per model mm, pitch −3°, and yaws 0°, ±47° and ±75°. It follows the same material point using the triangle and barycentric coordinates of each visible sample. For disappearing surfaces it also runs the test from the earlier endpoint. The largest displacement in the image plane over all these samples is sensitive to small exposed edges. It measures motion in a fixed head frame with the hair off. The paired beauty crops use the viewer and capture lighting at 0° pitch.

| Head | Worst step before → after, mm | Press release at frame 12 | Tongue rise at frame 18 | Smaller / larger / tied intervals |
|---|---:|---:|---:|---:|
| Arun | 10.14 → 6.23 | 6.93 → 4.20 | 10.14 → 4.41 | 18 / 7 / 149 |
| Orla | 8.80 → 6.05 | 7.83 → 4.01 | 8.80 → 3.80 | 13 / 8 / 153 |
| Ren | 10.71 → 7.13 | 8.21 → 4.57 | 10.71 → 4.84 | 18 / 9 / 147 |
| Ivar | 9.39 → 5.85 | 8.63 → 4.84 | 9.39 → 4.28 | 13 / 15 / 146 |
| Mara | 10.01 → 5.05 | 7.28 → 3.54 | 10.01 → 4.14 | 16 / 9 / 149 |

Frame indices start at zero. Each step ends on the named frame. Some movement occurs earlier. Orla's frame 17 step grew from 2.47 to 4.35 mm. Ivar has more larger steps than smaller ones. All five retain a rapid open-to-narrow syllable change around frames 136–137, where the lower lip and incisors also move quickly. A fast jaw motion alone does not establish a defect. The counts in [the interval report](speech-timing.json) include both favourable and adverse changes. Visibility and contact tests cannot decide whether a smile looks natural.

## Shared cause and limits

- A vertical opening lifts the cheek to clear the back teeth. Previously that lift was still strong as the lips spread and then dropped as the jaw crossed a narrow range. The early lift now diminishes with bilateral spread relative to vertical lift. A free jaw opening and a unilateral pull retain their support.
- With M giving way to A, the pressure release and jaw opening are linked. The original product of two ramps delayed motion and then released both constraints together. During the overlap, the slower of the two movements bounds the release after the inward swing. The two endpoints retain their fitted shapes.
- Applying that early release throughout the rig caused [contacts on all five people](discarded-general-ramp.log), including 42 flagged intervals on Arun's highest level. That trial was discarded. With the narrower change, [all 660 changed intervals](transfer-sweep.log) cleared on each of 15 meshes. The comparison includes 113 subdivisions of each standard path, baked 15 and 30 Hz clips and additional 60 and 120 Hz speech samples. The regular publication checks still run on the rebuilt assets.
- Several unsupported corners still look dark in a wide opening. An inner wall can obscure enamel or tongue in a real mouth too. Exposing every tooth would be a poor objective. Inspect the paired film in addition to the counts.

## Recheck

Run this from the checkout with the same asset directory for both trials. The viewer roots must contain the two versions of `web/poses.js` and `web/performance.js`. The output directories here include the complete readings for the [earlier](speech-without-transfer) and [revised](speech-with-transfer) calculations. The public export checks are separate.

```sh
python scripts/inspect_speech.py arun orla ren ivar mara --assets "$HEADS" \
  --viewer-root "$VIEWER" --out "$OUT" --hz 30 \
  --angles 0 25 -47 -60 -75 --visible 0 -47 47 -75 75
python -m unittest tests/test_projection_checks.py tests/test_spread_vowel.py
node --test tests/performance.test.mjs
```
