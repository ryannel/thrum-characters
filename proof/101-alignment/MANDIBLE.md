# Why do the correct teeth and tongue disappear?

24 December 2026. A development experiment against Nessa’s [fixed cameras](../100-cast/ANGLES.md). Start with [the left smile](http://127.0.0.1:5301/?study=ray1&case=smile%2Fleft), [right oblique AA](http://127.0.0.1:5301/?study=ray1&case=aa%2Fright45) and [low AA](http://127.0.0.1:5301/?study=ray1&case=aa%2Flow). The two output runs are `rayprior1` and `rayglide1`. Both use the same calibration and the same [pixel evidence](ORAL.md). The new path remains experimental.

## First hit and hidden layers

An apparent absence has at least two causes. Cast rays through the strongest estimated image regions and compare the actual closest hit to an independent pass through each complete material including its hidden surfaces. Report the first hit ID of every occlusion. Blue means the exposed material is outside the possible image region. Grey means a near miss within a circular margin of the camera registration error with a floor of 0.3 mm. The other strong reference pixels split into visible (mint), hidden by another surface (orange) and no projected material at this location (pink). Retain separate measurements for each dental row and the combined enamel, in addition to the earlier contour, position, area, and Dice metrics. Units are projected area in mm². The script does not use a local shift to rescue a miss.

| Strong evidence, camera | Core | Visible | Hidden | No layer | Within margin |
| --- | ---: | ---: | ---: | ---: | ---: |
| Smile left, enamel, new | 233.3 | 67.3 | 132.2 | 28.6 | 5.1 |
| Smile right, enamel, new | 238.2 | 105.6 | 86.1 | 36.5 | 10.0 |
| AA right oblique, tongue, old | 173.1 | 0.2 | 2.9 | 168.0 | 2.0 |
| AA right oblique, tongue, new | 173.1 | 55.2 | 8.0 | 96.8 | 13.1 |
| AA low, tongue, old | 269.6 | 112.3 | 0.2 | 149.5 | 7.7 |
| AA low, tongue, new | 269.6 | 43.7 | 0.1 | 220.0 | 5.8 |

A first hit at skin includes the lining, lips and cheeks. The other IDs are 2–4 eyes, 5 upper teeth, 6 lower teeth, 7 tongue, 8 gum. Of 132.2 hidden in the left smile, 132.0 first hit skin. The profile points to cheek and lip retraction. The oblique vowel instead needs a new tongue target. A correct area by itself can still describe a displaced surface. The two tongue measures deliberately differ. Total visible goes from 4.5 to 104.1 mm² in the right oblique against a 188.0 estimate. Only 55.2 of the new area falls on the strong target. The low camera is worse. Even in the favourable oblique too much of the lower molars remains in view. Any missing projection could also reflect a wrong camera or a contradictory generated reference. Removing an occluding layer in a diagnostic does not establish that it can safely be moved.

## Hinge, oral wall and tongue

The old lower incisor retreated roughly 16.6 mm at full drop. Estimate an axis from the two ear roots and dental frame, use the actual lower incisor, then solve rotation plus translation of a single rigid jaw. The [in vivo study of mandibular opening](https://pubmed.ncbi.nlm.nih.gov/41137937/) motivates coupling those motions. A [jaw and hyoid simulation](https://doi.org/10.1016/j.jbiomech.2007.12.001) found 5.8 mm posterior travel at 20.1 mm downward motion in a chewing cycle. It is a scale check. The initial slope, 24 mm drop and 0.215 posterior fraction here are modelling choices. The model estimates neither individual condylar surfaces nor forces. The new arc turns 13.39° with 6.43 mm forward and 3.98 mm downward translation. Lower incisor retreat is 5.16 mm.

With only the rigid jaw changed, the stock open control had **726 skin–tooth intersecting pairs**. In the editable copy transport the lower wall from its old frame to the new one. Drive separate lower-wall and closure correctives from the remaining stock opening weight, retaining the already fitted detail actions. The blade follows the jaw with a soft transition to the root and a volume correction at mid and full opening. Check interpolated motion separately. Smooth, closed geometry does not guarantee plausible tissue travel.

## Local replay

Set `s`, `p` and the offline environment as in [README](README.md). Use fresh names. A hinge build took 9.87 s. The two 209-state sweeps took 15.96 and 115.59 s. Both had zero reported failures. The 153-frame level-one motion took 59.34 s with zero contact failures. The low angle and obliques in `acting_motion1.mp4` still expose the visibility error. The new report takes about 8 s per file. No extra inference or rental was used for this experiment.

```sh
$p -m unittest tests/test_inspection_layers.py
$p $s/hinge.py vd8a newglide
for level in 0 2
do
  $p proof/100-cast/articulation100.py --label newglide --level "$level" --extra
done
$p proof/100-cast/motion_arc.py --label newglide --level 1 --steps 16 --movie 552 --states rest bite smile ee labial oo aa sad rest
$p $s/mouth.py vd8a raybefore --actions smile aa
$p $s/mouth.py newglide rayafter --actions smile aa
$p $s/compare_mouth.py raybefore rayafter layerchange aa/right45 aa/low --w 290
$p $s/history.py publish testlayers rayafter --before raybefore --gate
```

The gate flagged 25 worse, 52 improved, 343 stable, 136 unmeasured and six new. It is intentionally red. No individual look was repaired by hand. This test on one character cannot establish cross-character transfer. The unmeasured images include two rejected high cameras. The synthetic tests separate complete absence, layer displacement, foreground overlap, visibility, uncertainty, extra exposure and invalid masks independently of the appearance classifier.
