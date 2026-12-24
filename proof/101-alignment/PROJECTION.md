# Which physical tooth reaches the camera?

24 December 2026. **A better enamel outline can come from the wrong teeth.** [Switch between the two reopened dental builds](http://127.0.0.1:5301/?study=crownaudit1&case=smile%2Fleft) or [start earlier in the chain](http://127.0.0.1:5301/?study=firststage1&case=smile%2Fleft&stage=before). The first two visible patches in the original left smile comparison already line up best with slots 3 and 4 in `vd8a`, before the global seating and individual crown operations. This is an upper bound on what changing labels could achieve, never a set of replacement labels.

## Three different questions on the same rays

Trace the core of each upper photo segment ordered by counting from the centre toward the first four crowns on each visible side. Exclude pixels contained by two cores. The photograph supplies an order hypothesis. In steep views the first visible surface could belong to the opposite central incisor or the centre may be hidden. The true tooth identity is unknown. Use the independent [normal response check](TOOTH_FIELDS.md) to review whether estimated boundaries exist in the image.

For each tested reference pixel ask whether any visible upper crown is present, whether the proposed numbered crown is present and how many could match after the most favourable assignment. The latter is a dynamic program over the whole 14-tooth upper arch with optional skipped rows and slots. Each observed segment gets at most one rig tooth. No tooth can explain two segments and the labels retain their order. This oracle is deliberately optimistic. A relabel cannot make it score higher under those rules. The scores are percentages of core reference rays. They omit excess coverage and cannot stand alone as a fit objective.

| Left smile, recorded camera | Any upper | Best ordered | Count from incisors |
| --- | ---: | ---: | ---: |
| Earlier expression `vd8a` | 31.5 | 23.4 | 1.1 |
| Integrated controls `bound1` | 56.4 | 45.8 | 1.1 |
| Arch transform `seatclean2` | 68.4 | 61.4 | 0.0 |
| Lip walls `rimclean1` | 71.0 | 63.9 | 0.0 |
| Individual crowns `teeth2` | 83.9 | 75.5 | 1.1 |

The maximizing sequence from `bound1` onward is 3, 4, 5, 6. The front smile after the crown edit is 90.6% any and 82.6% with either assignment. The right smile is 74.8% any and only 48.1% even when freely reassigning in order. The trial lenses chosen from [the upper head](CAMERA.md) change the count-based score from 1.1 to 38.9% left and 2.7 to 21.9% right. They lower the best possible ordered overlap to 46.7 and 36.0%. Neither calibration and numbering combination explains these views. Lens choice alone cannot justify committing an anatomy change.

## Remove occluders in the measurement only

Render four independent depth tests from the unchanged pose. Keep the winning visible material and crown ID, the first upper tooth behind all other tissues and the projected extent of each isolated tooth. Classify each reference ray by the first place the proposed tooth fails. Confirm the counts add up exactly.

| Reopened `teeth2` | No such crown on ray | Behind another upper | Behind other tissue | Visible expected | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Smile front | 1468 | 287 | 519 | 10829 | 13103 |
| Smile left, recorded | 7005 | 1552 | 45 | 92 | 8694 |
| Smile left, trial | 4668 | 4 | 636 | 3386 | 8694 |
| Smile right, recorded | 6378 | 1426 | 120 | 223 | 8147 |
| Smile right, trial | 4540 | 1064 | 758 | 1785 | 8147 |
| Bite left, recorded | 6567 | 1532 | 112 | 54 | 8265 |
| Bite left, trial | 4848 | 4 | 1753 | 1660 | 8265 |

In the recorded left smile the 45 hits behind tissue are behind gum. Even removing every lip, gum and other tooth in the measurement would leave 7005 of 8694 without the proposed crown. The lip issue is real but cannot account for this projection miss under the stated order. With the trial lens the left bite has 1737 of its 1753 tissue blocks behind facial skin and 16 behind gum. The balance of causes changes with the camera. Test the cameras independently before inferring changes to lip motion.

Re-running on probable and possible masks moved left smile count-based coverage from 1.1% to 1.1 and 1.2% with the recorded camera, and from 38.9 to 38.5 and 37.7% with the trial. Changing subdivision from 1 to 2 moved any of the seven summary scores at most 0.38 percentage points across all nine views and tested camera variants. The profile error is already present before changing subdivision.

## Offline replay

Use [the environment](README.md) with `sourcegeo1` and its captures, [the neutral camera alternatives](NEUTRAL.md), and the five existing masters. Use fresh run names. All images and per-ray votes stay in the local review cache. The table shows fraction missed for each lens and the plates show fraction covered. The viewer controls switch between builds and show a second plate for other lens hypotheses.

```sh
$p $s/projection_trace.py projchain3
$p $s/projection_trace.py projchain4 --masters teeth2 --level 2
$p $s/history.py publish crownaudit1 projchain3_teeth2 --before projchain3_rimclean1
$p $s/history.py publish firststage1 projchain3_teeth2 --before projchain3_vd8a
$p $s/desk_check.py projectiondesk1 --study crownaudit1 --sample smile/left
$p -m unittest tests/test_projection_audit.py tests/test_field_support.py tests/test_view_conflict.py tests/test_tooth_depth.py tests/test_crown_surface.py
```

The five evaluation blocks in `projchain3` took 8.51, 9.51, 9.37, 9.36 and 9.38 seconds after input load. All matched the earlier diagnostic run's counts and votes. The level-two block took 12.61 seconds. The 21 tests include exhaustive comparison of small assignment problems and deliberate competition between an upper crown, another tooth, skin and tongue. No new actor, rental or charge.
