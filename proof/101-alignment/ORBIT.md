# Which tissue can the camera see inside the eye?

24 December 2026. A black wedge survived in a smiling eye under both directions of light. Contact was clear, including the lid and globe. At the same camera, rays were passing **between** them and reaching deep into the socket. Compare the [actual surfaces](http://127.0.0.1:5301/?study=seeorbitg2&case=smile%2FRight), [opposite rotation](http://127.0.0.1:5301/?study=seeorbitg2&case=oppose%2FLeft) and [independent photographs](http://127.0.0.1:5301/?study=seereyeg2&case=smile%2Ffront). The latter retain failures of the earlier eye fit. These tests are complementary.

## Method

The [orbital anatomy chapter](https://pure.amsterdamumc.nl/ws/portalfiles/portal/141731501/Imaging-of-the-orbit.pdf#page=89) describes the caruncle and crescent fold at the inner corner. Seeing some tissue there is expected. Treating every non-white pixel as a gap would erase it. Here the original topology connects a dry lid to a wet edge and a continuous inner lining. The first two bands are allowed. This convention is a proxy specific to the shared topology. It cannot identify histological layers from images.

On a reopened master `orbit_depth.py` uses parent faces attached before subdivision. Each visible triangle gets its actual material or lining order. The first visible surface wins at every pixel including through head turns with the nose in the way. Lens width is 42 mm at 422 pixels. The bearings are mirrored for the two eyes. View names inside the plates refer to the camera. Right and left refer to the actor. For each of 96 windows measure

* projected visible globe, iris including pupil, wet tissue and exposure past the first two bands in mm²
* depth step from a lining sample to the nearest visible lid or globe pixel in the same picture. Report the 95th percentile, maximum and area exceeding 3 mm
* area satisfying either deep condition, counting overlaps once, plus any visible globe in full closure.

Flags above 0.65 mm², review above 0.08 and paired tolerance of 0.09 are developmental triage settings. The 3 mm rule can fire when a legitimate sloping surface turns edge-on. Gold traces show shallow tissue. Look at the corresponding depth reading as well. This stress instrument cannot establish that the aperture is correct. Shrinking it to zero would clear most of the test. Always pair it with the original [observed opening and movement](PASSAGE.md), the contact grid and the light sweep. A held-out camera or person is a separate evaluation.

## Failure sequence on Nessa

Starting point is the [restrained fold master](LINES.md) `bankrest`. At 29° yaw and 6° pitch the right smile had 3.78 mm² of suspect exposure and a 13.45 mm 95th-percentile drop. On the left at the mirrored angle it was 4.73 mm². The other articles in this study use the same local desk and signed history.

1. Rolling the wet margin into the gap collided in partial closures. Constraining the cage against multiple gaze and lid states and fading with blink (`duct6`) survived 880 gaze states each at levels 0, 1 and 2. Exposure fell to 0.65 mm² on the right, but the neutral eye narrowed and 27 photographic readings regressed. [Compare lids](http://127.0.0.1:5301/?study=seereye6&case=smile%2Ffront). A smaller inward displacement (`seatduct1`) left 1.36 mm² and five regressions. Both were rejected. These scratch proposals in the private trial folder are not dependencies.
2. `conjunctiva.py` installs a native Blender node modifier after displacement. The rig samples both moving eye surfaces in local space. Two editable point fields control the margin and falloff inside the socket. Only the medial lining and its transition move. Follow the closest point up to a residual gap, adding an allowance proportional to the inverse face count for coarse chords. Fade each eye independently on the way into closure. A full-strength test without release caused 153 contact pairs in a closed blink at level two.
3. The first saved version (`glideeye1`) reached 0.02 mm² and 2.83 mm on the right at that angle. The [photograph check](http://127.0.0.1:5301/?study=seereyeg1&case=smile%2Ffront) still showed five regressions. Right neutral area in the frontal photograph is estimated at 187.55 mm². The starting rig showed 181.83 and the first slide 177.92. The posed area moved from 137.90 to 134.72 against 122.53. Inspect `.cache/review101/wink1.jpg`. Opposite lights at level four confirm a smaller dark gap. A halfway blink and steeper views can still see the lining.
4. Reducing the rim weight and spreading the contact patch (`glideeye2`) leaves 0.10 mm² at that turn, with eight improvements, no above-tolerance photographic regressions and 93 unmeasured readings of 225. Lowering it further (`glideeye3`) leaves 0.18 mm². There were 208 improvements in 300 correlated stress readings in each of the three variants. That count alone does not distinguish them. There is still visible dark tissue. No measured caruncle shape, tear layer, fully articulated lid model or runtime equivalent has been recovered.

## Replay

Set [the offline environment](README.md) first. Use fresh labels. The default slide is the first trial. The other settings below reproduce versions two and three.

```sh
$p -m unittest tests/test_eye_depth.py
$p $s/orbit_depth.py bankrest oldrim
$p $s/eyes.py bankrest oldphoto
$p $s/conjunctiva.py bankrest slide1
$p $s/conjunctiva.py bankrest slide2 --strength .46 --width 5.8 --until .94
$p $s/conjunctiva.py bankrest slide3 --strength .32 --width 6.8 --until .96
$p $s/orbit_depth.py slide2 newrim
$p $s/eyes.py slide2 newphoto
$p $s/history.py publish rimreview newrim --before oldrim --gate
$p $s/history.py publish photoreview newphoto --before oldphoto --gate
$p $s/relight.py slide2 lightcheck --pixels 566 --samples 16
for d in 0 1 2; do
  $p $s/gaze_matrix.py slide2 "usual$d" --level "$d"
  $p $s/gaze_matrix.py slide2 "extreme$d" --level "$d" --extreme
done
```

Run [resolution and interval checks](RESOLUTION.md) on any promotion candidate. Costs on this machine for the first slide were 3.67 s to build, 16.8 s for ray labels, 18.83 s for photographs and 26.71 s for the two Cycles renders. Zero new paid work. Nessa only. This is development.

## Full-resolution failure and layer stress

The second slide failed despite all 50 static combinations and 2,640 lower-resolution gaze cases clearing. The complete level 0–4 passage on `glideeye2` took 1,397 s. At level four the original fixed diagonal crossed at frames 38, 39, 99 and 118. Swept checks also failed on 37, 40, 100 and 119. The live diagonal missed all of these. Right eyelid parents 853, 857, 888 and 892 were involved. These indices locate this failure. They are never inputs to the solution.

`layer_strain.py` reopens one candidate, makes the same gesture with identical bones and keys twice, and switches off only the named modifier for the control. Keep the four vertices of every evaluated skin quad. Test all four oriented triangles so either diagonal can reveal a problem. Find the smallest and largest principal tangent stretches, area ratios and normal reversals relative to the unslid skin in the *same* pose. Count affected area just once per quad. Store numeric extremes, parents and corners in `layers.json`. A short stretch below 0.25, long above 3 or normal past 90° is a failure for an incremental slide. Short below 0.5 or long above 2 warrants inspection. This diagnostic cannot be applied to a large skeletal rotation as though it were a small edit. A fully inactive layer cannot clear its gate.

Limiting slide travel to 72% left 1.54 mm² exposed in the right turn and made one photographic check worse. More rim weight with 70% travel left 1.35 mm² and two worse. Instead diffuse the **displacement** over adjacent vertices before applying it to the active patch. Keep the original skin and its detail. Set diffusion iterations by face count, rounded, so doubling resolution gives roughly four times the steps.

| Variant | Shortest / longest at level four | Right / left turn risk mm² | Finding |
|---|---:|---:|---|
| Second slide | 0.00028 / 2.55 | 0.10 / 0.32 | Local reversals, swept contacts |
| Eight iterations at level four, 96.5% travel | 0.446 / 2.15 | 0.16 / 0.35 | Clear contact sweep, some very compressed triangles |
| Sixteen iterations at level four, 96.3% travel | 0.578 / 2.07 | 0.16 / 0.37 | Lower strain in the same windows |

Extremes here are for the ten zero-based frames in the command below, both eyes, both diagonals. Reproduce the second and later slides using fresh copy names. The original second-slide diagnostic incorrectly wrote a boolean stop flag in the action field. Its frame indices and vertex measurements were correct. The script now writes the action name. The ten-frame comparisons took 77, 102 and 84 seconds. The solver did not use a list of failed frames or select a different setting for one eye.

[Eight-step socket](http://127.0.0.1:5301/?study=seeorbitg6&case=smile%2FRight) · [Sixteen-step socket](http://127.0.0.1:5301/?study=seeorbitg7&case=smile%2FRight) · [Photo cross-check](http://127.0.0.1:5301/?study=seereyeg7&case=smile%2Ffront). Both retained eight improvements, 124 stable and 93 unmeasured versus the starting eye in the photographic assessment. Both still have 36 of 96 suspect exposure areas above 0.65 mm², down from 64. The eight-step master `glideeye6` cleared the 2,640 gaze cases, 50 static gates (101.72 s), level-two film (163.98 s) and the complete 650 frames and 645 linear intervals at levels 0 through 4 (1,571.88 s). These numbers cover contact, not appearance or anatomical fidelity. The sixteen-step master `glideeye7` cleared 50 static cases in 87.34 s and the six-frame high-resolution contact window in 51.73 s. Keep the longer tests separate. No new spend.

```sh
$p -m unittest tests/test_layer.py tests/test_eye_depth.py tests/test_contact_sites.py
$p $s/conjunctiva.py bankrest slide6 --strength .46 --width 5.8 --until .94 --travel .965 --diffusion 8
$p $s/conjunctiva.py bankrest slide7 --strength .46 --width 5.8 --until .94 --travel .963 --diffusion 16
for k in slide2 slide6 slide7
do
  $p $s/layer_strain.py "$k" "stress$k" --levels 4 --frames 17 36 37 38 39 40 41 99 100 101
done
$p $s/layer_strain.py slide7 wholelayer --levels 4 --gate
$p $s/intervals.py slide7 allfive --levels 1 2 0 3 4 --gate
```

The sixteen-step run also cleared the 2,640 gaze cases and 130-frame level-two film (149.26 s). Across the 130-frame full-resolution layer check (913.59 s), 82 frames merited inspection, 43 were close and five were inactive. Minimum and maximum principal stretches were 0.560 and 2.068 and the lowest normal cosine was 0.671. No hard stops in this layer check. The layer reaches 4.93 mm displacement on the internal lining. Evaluate the [combined editable action](INTERACTION.md) independently.

The separate interval replay of `glideeye7` (`runningge7`) took 1,246.32 s locally. No classified contact failures in 650 evaluated frames and 645 straight triangle sweeps at levels zero through four. This only tests the sampled performance and linear interpolation of evaluated vertices. It does not bound the continuous Blender driver path between samples. No rental.
