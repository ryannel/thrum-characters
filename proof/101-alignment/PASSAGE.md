# Blinks combined with expressions and gaze

24 December 2026. A closed eyelid can hide intersecting tissue. A good-looking blink at rest can fail on the way out of a smile. Test the actual evaluated mesh across the compound controls. The [surface response](RESPONSE.md) trial `field5` is the starting point. All renders and masters remain local, $0 additional cost.

## Replay

Use the [study environment](README.md#reproduce-the-first-comparison) and fresh output names. Each trial opens its parent, adds to a copy, then validates after reloading. The movie and test matrices are separate.

```sh
$p -m unittest tests/test_dynamics.py tests/test_ocular.py
$p $s/passage.py field5 early --stationary
$p $s/gaze_matrix.py field5 before
$p $s/joint_blink.py field5 corrected --full --stress --follow .32
for level in 0 1 2
do
  $p $s/gaze_matrix.py corrected "normal$level" --level "$level"
  $p $s/gaze_matrix.py corrected "extreme$level" --extreme --level "$level"
done
$p $s/gaze_report.py failures before normal0
$p $s/passage.py corrected passage1 --size 532
$p $s/passage.py corrected passage2 --level 2 --no-movie
$p $s/eyes.py corrected lids
$p $s/history.py publish lidreview lids
```

Open `.cache/review101/passage1/orbit.mp4`, `actions.jpg`, `passage.json`, `.cache/review101/failures.png`, or the [published eyelid evidence](http://127.0.0.1:5301/?study=sockets7&case=smile%2Ffront). The development trial called `corrected` above is `shield7` locally. `--stationary` is the early ablation with only skin look keys and no eye rotation. Normal tests move both the eye bones and the look keys independently of the blink fraction. Use `--fine` for extra samples near the seal. The anatomical right is the left of the frontal image.

## Mechanism and stress tests

* Sampled at 24 fps, a 130-frame passage visits rest, smile with closure and eye turn, open and rounded vowels, sadness and return to rest. Sweep yaw, pitch and light. Log contacts and material displacement, velocity, acceleration, principal stretches and area ratio per region, plus worst triangle and frame. Acceleration is centred on the previous frame. These measures work for any persistent topology. Rigid head or limb motion should be removed before interpreting travel as local motion. The principal stretches are insensitive to rigid motion and do not alone prove orientation or a collision-free path.
* Cross rest and seven gestures with seven simultaneous eye aims and ten closure fractions, including 0.933, 0.955 and 0.98. Then test eight more extreme directions with five fractions including full 22° horizontal and 18° vertical controls. Test for surface intersection, more than 0.12 mm² visible globe at seal, and any point on either globe more than 0.002 mm away from the prescribed rotation about its own bone. The first prototypes subtracted centroids and could miss translation. The revised check tests the absolute pivot. Use that version for comparisons.
* Remove the automatic blink amount in each gesture before measuring voluntary closure. Fold the upper and lower margins toward a common rotation in normalized ellipsoid coordinates. The original lid system in [study 100](../100-cast/close_lids.py) assumed unchanged rest geometry everywhere. Here check rest compatibility on the actual margin and lining, including the full stack of other gesture correctives. Eyeball motion is independent of the look displacement in the skin.
* The shared rotation is an approximation. [Detailed spatio-temporal reconstruction of eyelids](https://la.disneyresearch.com/wp-content/uploads/Detailed-Spatio-Temporal-Reconstruction-of-Eyelids-Paper.pdf) and [eye reconstruction for digital humans](https://cgl.ethz.ch/Downloads/Publications/Dissertations/Ber18.pdf#page=103) motivate a moving boundary and an interface to the eyeball. This does not resolve a tear film, anatomical muscle force, fluid or friction.

## Results and failures

The first passage had five failing frames. The original base cage failed 338 of 560 compound samples. The linear trial (`--linear`, `shield2`) failed 253. An earlier nonlinear release of the expression and a partial retraction of look displacement (`shield3`, default) failed zero at level zero, three at level one and zero at level two. These three failures were in the upper outer fold, rows 6–7, during a 12° down gaze in sadness above 95% closure. Reducing the shared rotation to 0.45 left two failures. Zero rotation still failed the larger angular range. This location was established by transporting a temporary row and column attribute through subdivision.

Retract the entire skin look displacement through closure and ease compounded diagonal displacement (`--full`, `shield6`). All 560 positions at each of levels zero through two then cleared, but three extreme samples still failed at the cage, including the globe intersecting the lid at seal in two vowels. The final tested option adds saturation to the skin term at large excursions, leaving both eyeballs' angular excursions intact. Shared rotation 0.32. No failures in the 560 and 320 grids at any of the three levels. Maximum measured rigid errors below 0.0004 mm. The reopened Blender passage also had zero contact frames at levels one and two. Local times were 7.64 s to build, 42/219/298 s for the three standard grids, about 20/124/214 s for the extreme grids during concurrent jobs, 65 s for the movie and 88 s for the independent level-two passage. These are discrete controls and one subject, not a proof over all possible curves or runtime packages.

## Compare to the photographs

Use `eyes.py` to register the rest and action to one fixed plane per eye. Use both original and mirrored landmark readings. Their disagreement and the residual of camera registration identify weak observations. The detectors share weights. They are correlated. Independent evidence is needed at the tear duct. The gold loop is the initial reading. The grey-blue contour is the mirrored reading. The turquoise area uses nearest actual globe triangles. Purple identifies the inner surface of the eyelid using a temporary interpolated row coordinate. It can be visible without there being a hole. The crosses show predicted and projected pupil centres. Compare their change separately from the opening, both upper and lower lid motion at fixed columns, height and frontal overlap. A false sliver of separation between landmarks is common in closure. If *both* readings are below 1.55 mm, use a zero-area target. Test the mesh itself with a much stricter closure limit.

The first final-candidate report has 225 rows, 39 failed, 90 weak, 3 rejected, 16 for review and 77 close. The largest errors recur at the low camera, including both neutral eyes open too far. In the frontal smile, the observed height decreases by approximately 3.00 and 2.82 mm versus 2.55 and 2.00 mm on the mesh. The lower margins lift by roughly 0.91 and 1.09 mm versus 0.55 and 0.64. These are optical estimates at the registered scale. No hidden lining or unreliable angle was relabelled as a pass. A contact-free animation still needs its shape corrected.
