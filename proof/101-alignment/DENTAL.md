# Form the teeth in the master and articulate the result

24 December 2026. **Editing the tooth surfaces improved several views. The mouth is still short of the target.** Compare [each visible crown](http://127.0.0.1:5301/?study=individual2&case=smile%2Ffront&region=UL1&metric=overlap) with [the whole mouth](http://127.0.0.1:5301/?study=wholearch1&case=aa%2Ffront). [Camera and observation provenance](CROWNS.md), [rig and arch](ARCH.md). Nessa is the main development case. No new spend or held identities. Keep all study assets private.

## What changes

The old body fitter left the crowns largely generic. Here every visible tooth and its surrounding gingiva can take on a new three-dimensional shape. [`dental_surface.py`](../../pipeline/harness/dental_surface.py) solves in neutral millimetres. It uses the same weighted spatial basis, triangle differentials, calibrated camera derivatives and reference-to-material sampling as the facial response. A single smooth field reaches across disconnected crown and gum boundaries. A rigid placement recovered from the original jaw bone transports this field to every pose. The deformed crowns, not the resting templates, participate in every contact test.

Each observation contributes both directions of the correspondence between a measured tooth edge and its current projected boundary. A cut made by a lip says little about the shape beyond it. Use free edges inside the observed aperture, downweight poorly aligned directions and large errors, omit far-side tooth numbers at a turn, and keep general arch support when individual IDs are unreliable. The additional height experiment (`--span`) compares two projected ends of the same tooth. A partly occluded height is only a lower bound. Hidden tooth surfaces, including roots and occlusal details unseen in the photographs, retain the prior or follow the smooth field. This stage uses calibrated boundary and visibility evidence. A portrait normal prediction is not a measured intraoral scan.

The first candidate cleared all ten poses but clipped in four transitions at 75% AA. There were five intersections in each of rest, smile, bite and sad to AA. Add the failing frames to the constrained solve. Separate originally clear triangle pairs in their actual posed coordinate systems. Only insertions in the same gum are exempt. Recheck all 209 samples. Save the finished surface to one independent, static shape key named **Fitted crowns and gums** on **Teeth**. Reload and verify the full evaluated vertex array in neutral and each expression against the intended deformation. A non-neutral jaw action never drives this identity layer.

## Results and limitations

* `teeth1` ran in 57.51 s. Maximum difference on reload 0.000314 mm. The upper left canine's vertical extent in head space changed from 8.93 to 9.72 mm. 209 configurations at each of levels 0, 1, 2 passed the original contact sweep (25.42, 86.31, 168.97 s). The stricter cross-arch checks run in the solver at level 0. Passing samples cannot certify intervals or visual quality.
* Mean per-tooth overlap on 84 fixed observations at level 1 rose from 0.6452 to 0.6879. Smile front 0.710 → 0.796, left profile 0.737 → 0.856 on **two** assigned teeth, bite front 0.633 → 0.763. Smile low fell from 0.816 to 0.747 and right three-quarter fell from 0.612 to 0.600. Frontal lower enamel visible in the smile increased to 88 mm² against an estimated 22. Frontal AA lower enamel rose from 44 to 57 against 92. The AA tongue and gum still differ significantly in oblique views and the overextended lip obscures the wrong areas. Do not select this as a hero master.
* `teeth2` ran in 58.94 s and differed by at most 0.000353 mm after reload. [Height vs boundary fit](http://127.0.0.1:5301/?study=seeheight&case=smile%2Fleft) brought mean overlap to 0.6909 with 10 improvements, 5 regressions, 654 stable and 25 unmeasured checks. Smile left 0.888, low 0.766 and front 0.789. Stronger length terms and a denser basis did not resolve the front vs low tradeoff. An upper-tooth registration gain cannot make a missing tongue or an unsupported upper lip correct. Use a staged fit and check the same actual geometry from every previous bearing.

## Replay

From [the study environment](README.md#reproduce-the-first-comparison) and with the [assignment cache](CROWNS.md). Use unused IDs. The two slot caches were independently checked for identical views, claims and labels. Keep the same slot file for both sides of any report. Reports use the same fixed cameras at both stages.

```sh
$p -m unittest tests/test_crown_surface.py tests/test_crown_labels.py tests/test_crowns.py tests/test_tooth_depth.py
$p $s/crown_sculpt.py rimclean1 teeth1 --slots slots1
$p $s/crown_sculpt.py rimclean1 teeth2 --slots slots2 --span 3
$p $s/crown_review.py teeth2 crownspan2 --slots slots2
$p $s/history.py publish seeheight crownspan2 --before crownv2
$p $s/oral_plate.py dent2t rimclean1 teeth1 teeth2 --titles Before Contour Height --states smile/front smile/left aa/front bite/right45 --pixels 300 --light 45
for x in 0 1 2
do
  $p proof/100-cast/articulation100.py --label teeth1 --level "$x" --extra
done
$p $s/mouth.py rimclean1 smilebase1 --actions smile aa bite ee labial
$p $s/mouth.py teeth1 smiletest1 --actions smile aa bite ee labial
$p $s/history.py publish wholearch1 smiletest1 --before smilebase1
```

Tests use known projection and articulation on synthetic disconnected arches, including abnormal motion of one vertex, an introduced opposite-gum intersection, a censored edge and an attempted reserved-camera fit. These test mechanics. They do not prove blind likeness or realism.
