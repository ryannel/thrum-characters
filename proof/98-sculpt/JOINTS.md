# How much skin is stretching?

24 December 2026. A contact-free take can still contain triangles with disastrous stretch. Reopen [the earlier master](ARTICULATION.md), evaluate the rig on every frame and take the two singular values of the deformed map from each rest triangle in its own orthonormal coordinates. At frame 44 of the reach one small triangle in the underarm expanded 16.53 times in its most stretched direction. This is a local defect. It does not imply the whole shoulder grew sixteenfold.

## Two problems, two interventions

- First preserve the spacing of the surface at rest. Find compressed regions close to joints by comparing the posed, fitted skin to the parameterized body. Test both diagonals of every quad, its Catmull–Clark limit and the next subdivision. Adjust nearby cage points with a smooth, screened displacement. Repeat for the displaced layers. The first detector on the cage alone missed an almost collapsed triangle that emerged at the second subdivision near the hip. The adaptive detector checks again within each layer.
- Then sample the actual weights on the Blender Multires surface with the armature off. Map the evaluated vertices back to the cage using the temporary quad UV grid. Fit a small change to each existing corrective with a differentiable penalty on both principal stretches at two fractions of its canonical swing. Try to preserve the direction of the oriented area. The drivers still read local joint quaternions. The optimizer never sees an animation frame. A limit stencil approximates the change in Multires positions, so judge the result on Blender readback.

| Tested master | Level | Shoulder peak at 44 | Shoulder peak at 97 | Shoulder triangles above 1.65 at 44 | Knee minimum at 97 |
| --- | --- | ---: | ---: | ---: | ---: |
| sealed2 | 1 | 16.532 | 12.444 | 186 | 0.368 |
| lift67, rest only | 1 | 4.071 | 2.954 | 150 | 0.368 |
| elastic9 | 1 | 2.183 | 1.830 | 22 | 0.570 |
| lift67 | 2 | 4.241 | 2.911 | 610 | 0.355 |
| elastic9 | 2 | 2.423 | 1.938 | 85 | 0.576 |

The six fitting views went from 0.96219 to 0.96218 mean outline overlap and from 5.470° to 5.483° on the mean of their median angular errors. The adaptive pass retained 91% of the original displacements on affected areas before solving. Maximum local movement at level two was 8.14 mm, median 0.014 mm across the selected patches. Inspect `review/elbow-rest.jpg` and `review/adaptive.jpg` under `.cache/sculpt98/E`. I see a softer underarm changing continuously during the reach. The shoulders and knees still need more anatomical definition.

### Rejected alternatives

- `elastic1` optimized the two hips individually and both pulled the same narrow patch. Five of nineteen tested frames had intersections. Protecting the midline and the rigid head fixed those samples. This is still a local approximation, without coupled pose interpolation.
- `elastic4` had zero contacts at level one, yet the finer sweep caught underarm crossings at frames 34–36 and 56. Directly fitting the corrective on level two, `elastic5`, also crossed. Stabilizing the rest mesh worked better. `elastic6` passed the entire level two sweep, but one hip triangle still stretched 5.87× in the bend. The adaptive test reduced that to 2.29× in `elastic9`. `elastic7` reduced it further to 1.93× by discarding most of the measured joint relief. Its normals and shape changed more. Retain `elastic9`.
- Both levels of `elastic9` had zero detected contact frames across the full 145-frame take. Across the entire body the extreme stretches are now on the blink, with 0.052–3.946 at level one and 0.031–4.896 at level two. These can still distort a material. The test only checks triangulated positions at sample times. It gives no guarantee for continuous time, higher levels, other poses or other people.

## Offline replay

Start with `hinge2`, `sealed2` and the environment in the [articulation replay](ARTICULATION.md). Sample plots and logs are private.

```sh
$p $s/flex.py --source hinge2 --label vent67 --floor .67 --restore 1 --tighten .55
$p $s/master.py --source vent67 --label lift67 --sigma 30 --correctives 95
$p $s/master.py --source vent67 --label elastic4 --sigma 30 --correctives 95 --strain 38
$p $s/master.py --source vent67 --label elastic5 --sigma 30 --correctives 95 --strain 38 --sample 2
$p $s/flex.py --source hinge2 --label vent79 --floor .79 --restore .18 --tighten .70
$p $s/master.py --source vent79 --label elastic6 --sigma 30 --correctives 95 --strain 38
$p $s/flex.py --adaptive --source hinge2 --label vent7 --floor .79 --restore .18 --tighten .70
$p $s/flex.py --adaptive --source hinge2 --label vent8 --floor .76 --restore .66 --tighten .68
$p $s/flex.py --adaptive --source hinge2 --label vent9 --floor .8 --restore .91 --tighten .78
for n in 7 8 9
do
  $p $s/master.py --source vent$n --label elastic$n --sigma 30 --correctives 95 --strain 38
done
$p $s/joint_fields.py sealed2 lift67 elastic9 --sources hinge2 vent67 vent9 --name elbow-rest
$p $s/joint_fields.py elastic6 elastic7 elastic8 elastic9 --sources vent7 vent8 vent9 --name adaptive --level 2
$p $s/sweep.py --label elastic9 --level 1
$p $s/sweep.py --label elastic9 --level 2
$p -m unittest tests/test_sculpt_elastic.py
```

Rest-layer solve 4.43 s. Master, driver fit and reload 7.01 s. Full sweeps 32.37 s and 102.30 s locally. No new API calls, no rentals, US$0 incremental spend. This joint comparison uses the same face and hand cage as `hinge2`. Reapply the hand fine layer when assembling the complete body.
