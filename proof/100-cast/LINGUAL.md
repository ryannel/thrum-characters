# Nessa · lingual volume and articulation

24 December, development geometry. Start at [the calibrated arches](ORAL.md). This is an inferred mobile part inside the oral cavity. The measured volume is that of a closed mesh proxy. It is not a full anatomical tongue volume or a measurement on a real person.

## Motivation and scope

The previous rig lost about 21% of its mesh volume on opening and 25% on protrusion. In low-angle AA the tongue almost disappeared behind the lower incisors. The [functional anatomy review](https://pmc.ncbi.nlm.nih.gov/articles/PMC13045644/) motivates approximate volume conservation. [Seeing Speech](https://seeingspeech.ac.uk/creating-the-animations/) illustrates how articulatory targets differ across gestures and what MRI and other views can establish. No footage, training data or assets from either source were incorporated. A synthetic portrait cannot determine where the hidden root sits.

* Validate directed edge pairing, orientated volume and plausible scale first. Fit in lip-centred coordinates, preserve root attachment, follow the inferred mandible arc, and solve one scalar volume constraint in a flexible band. The tip and root stay outside the compensation zone. Sample the intermediate shape as well as either end. Bake the difference into editable, driven keys. Couple protrusion to a minimum opening in the same bone and soft-tissue driver used for the arch.
* In `palate1`, volume was good and AA improved but a thin flat blade was still visible on protrusion. A first attempt to preserve more tip thickness hit the lower teeth at 30% travel. The revised shared blade gain of 0.64 in `palate2` cleared that case. No action-specific edits to the teeth.
* Rest changed from 12,930 to 17,794 cubic mm. Reopening `palate2` gave 180 cage and 189 level-one samples over nine trajectories. No crossing in the tested region. Largest absolute relative excursion 0.372%, AA below 0.06%. A separate exploratory grid with extreme simultaneous extension and jaw travel reached 1.95%. These results do not guarantee arbitrary simultaneous controls.
* Reopened broad articulation sweep at levels zero and two gave 152 clear samples each (16.63 and 106.92 s). An additional moving camera/light pass gave 171 clear oral samples at level one (84.44 s). Install and tongue sweeps took 3.8, 10.48 and 64.40 s respectively. Local compute, $0 additional provider cost.
* Look at `palate2/tongue0.jpg`, `roomc/aa_mouth.jpg`, `palate2/acting_motion1.mp4` and the editable `palate2/Nessa.blend` in the private study cache. The tongue still reads broad and angular in some views. The AA three-quarter photo shows a higher tongue, and OO still shows enamel through a long opening. The contact result alone is insufficient. Raising the tip for a lingual consonant needs a distinct control. No holdout claim.

## Offline replay

Use the environment in [ORAL](ORAL.md) and a fresh output directory. Reports hash the saved input.

```sh
$p $s/tongue100.py --master archc --label palate2 --thumb 328 --steps 19
$p $s/tongue100.py --label palate2 --level 1 --steps 20
for l in 0 2
do
  $p $s/articulation100.py --label palate2 --level "$l" --extra
done
$p $s/motion_arc.py --label palate2 --level 1 --steps 18 --movie 568 --states rest smile rest aa rest oo rest tongueOut rest
$p -m unittest tests/test_cast_lingual.py
```

Continue with [multiview mouth motion](VIEWS.md).
