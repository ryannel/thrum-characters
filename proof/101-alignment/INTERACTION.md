# Does the face move the same way when the body moves?

24 December 2026 · Nessa, development. [Combined action](http://127.0.0.1:5301/?study=combined2&case=bend%2Fbody&frame=95&metric=peak&region=chin) · [Line of sight](http://127.0.0.1:5301/?study=seevisionpair&case=reach%2Fbody&frame=56&region=mouth&metric=primary).

## What happened

On the second of two 145-frame takes the largest interaction on the head was 0.774 mm under the chin in the open vowel at frame 95. It was 0.791 mm on the control cage. At subdivision one the eyeball, teeth and tongue peaks across the film were 0.00055, 0.00073 and 0.00037 mm respectively. There were 29 effects to inspect and 799 beneath their alert thresholds. The two versions were stable on all 828 comparisons at this level. At cage resolution two changes crossed the comparison tolerance. Retain the lower-resolution run as a separate experiment.

The hand blocks more than 1% of the projected visible mouth at frames 39 through 57. At frame 56 it blocks 77.76% in the main camera and zero in the reflected bearing. The hand and fingers obscure the lips as well as exposed interior structures. The whole region reappears later. The reports retain both bearings and all individual structure counts. Comparing the second run to the first left 78 stable rows and two without enough evidence. Playback on desktop and a 390-pixel viewport, switches between versions, byte ranges, stepping and deep links were checked in Chrome. Both films are local.

The saved clips on both assets at levels zero and one had zero flagged crossings among the screened pairs, at the sampled frames on the neutral and live triangulations and between them under linear travel on the neutral triangles. Eye assembly contacts and gum to tooth contacts are deliberately counted separately. The bound version also kept 4,300 checks across the static controls stable and 1,731 measured expression checks stable, with 911 weak observations. The underlying photo mismatch is substantial. In particular inspect the compressed looking upper lip, incisor exposure and profile. There is no matching combined photograph here. The test does not award likeness, anatomical correctness, a valid engine import or a transfer pass.

## Method

The motivation for looking at combined responses is related to [Disney Research on physical enrichments of facial rigs](https://studios.disneyresearch.com/2017/04/24/enriching-facial-blendshape-rigs-with-physical-simulation/). This experiment changes actual controls and measures the surface. It does not simulate tissue.

`combined.py` makes a fresh editable copy, preserves the source actions and keys the same 130-frame facial take inside the 145-frame reach and bend, with seven initial and eight final neutral frames at 24 fps. `interaction.py` reopens that copy, reads the playing channels and eye rotations, then evaluates the face controls alone, body alone, both and neither. Subtract the body's effect using the head bone's transform, without aligning a deforming feature to itself. For every homologous indexed surface point compute

    effect = (together − body) − (face − neither)

The interaction panel shows the length of this vector. The maximum over each triangle drives its colour. Region rows retain area-weighted RMS expression length, direction, 95th percentile, peak, source vertex and time. The effect can be legitimate at the neck. Large responses on rigid parts merit investigation. The heat map does not measure error against the artist's target. In particular a frozen smile can have a zero interaction. Check [paired expression evidence](README.md) independently.

`occluder.py` renders the actual scene and the isolated head in each fixed camera with identical rays. A retained lip hiding a tooth is part of the mouth fit, whereas the hand in front of the same tooth counts as external blockage. Each triangle takes the majority region label. The denominator is only the projected support of the region in the isolated head. No support gives no measurement. The score for mouth combines lips including corners, teeth, gums and tongue. Peak obstruction above 10% fails that camera, and above 1% calls for inspection. These are review settings. The clip frame in a partial run is relative to its start. The hover and rendered header retain the absolute source frame. Two simultaneous views of the same mesh cannot confirm that a reference photo is correct.

## Repeat offline

Use the [study environment](README.md#reproduce-the-first-comparison) and fresh output names. The incoming master is [slide seven](ORBIT.md). The bound version uses the [posterior knee slide](MECHANICS.md). For quick visibility testing restrict to `--start 49 --end 62`. A paired report requires equal time ranges, action, settings and measurement code. The comparison names below are examples.

```sh
$p -m unittest tests/test_coupling.py tests/test_sight.py
$p $s/carrier.py glideeye7 carrierx
$p $s/knee_slide.py carrierx supportedx
$p $s/combined.py glideeye7 priorx
$p $s/combined.py supportedx takex
for k in priorx takex
do
  $p $s/interaction.py "$k" "paired$k" --gate --video
  $p $s/combined_report.py "paired$k"
  $p $s/occluder.py "$k" "sight$k"
done
$p $s/history.py publish combinedx pairedtakex --before pairedpriorx
$p $s/history.py publish visionx sighttakex --before sightpriorx
$p $s/clip_check.py combotestx --study combinedx --region chin --metric peak
$p $s/clip_check.py camerax --study visionx --region mouth --metric primary
```

The local masters are `speak0` and `speak1`. Main runs `coupledb` and `coupled1` took 262.04 and 270.71 s. Cage runs `coupledpre` and `coupled0` took 62.19 and 74.75 s without video. Visibility runs `vision0` and `vision2` took 94.19 and 94.18 s. The second editable copy took 8.31 s. No paid calls or rentals.
