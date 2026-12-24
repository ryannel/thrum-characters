# Seeing the tongue is insufficient

24 December 2026. [Compare the layers](http://127.0.0.1:5301/?study=bladefit4&case=aa%2Fright45&region=lower_teeth) or [look below the chin](http://127.0.0.1:5301/?study=bladefit4&case=aa%2Flow). Development, Nessa, [same proxies and limits](ORAL.md). This is an editable candidate for further study. **Rejected as a final mouth.**

Starting from [the modified mandible](MANDIBLE.md), sample a small family of smooth fields in oral coordinates. They describe extension, lift, root transition, width, dorsal and ventral shape and tilt. Preserve root and enclosed signed volume. Rank shapes using simultaneous tongue overlap and projected area through the entire assembly. Give some extra weight to the weakest camera, retain a cost on strain and do contact tests on the most promising shapes. There is one control vector, shared by all cameras. A delayed advance and a midpoint volume correction are editable on the Tongue object. The near-total lack of radial information from this test is why a good fit cannot prove interior anatomy.

The four source photographs with at least 16 mm² of confident visible tongue, acceptable direct/mirrored agreement and a non-profile bearing were used (none reserved). Initial, linear advance had poor clearance in transit. A first installation check assumed the unposed armature and key coordinates were equal within 0.0002 mm. Their spread reached 0.00042 mm before any change, so the guard now uses a 0.001 mm absolute bound. The first reload also caught a missing interim digest. The final run (`blade4`) checks the reopened displacement at 0.00015 mm maximum error. It scored 2,470 shapes including local refinements, measured <0.19% total volume drift in 17 checks between rest and the vowel, and tested all 209 movements at each of levels 0 and 2. A further 204 in-motion samples at level 1 showed no contact. This is discrete sampling. Edge length ratios reached 0.55 and 1.63 relative to the old vowel. The central notch on the tongue is conspicuous under raking light.

| Vowel view | Tongue Dice, before → after | Photo estimate, mm² | New visible tongue, mm² | Lower teeth Dice, before → after |
|---|---:|---:|---:|---:|
| Front | .85 → .90 | 492 | 457 | .47 → .47 |
| Right oblique | .40 → .76 | 188 | 234 | **.37 → .22** |
| Low | .24 → .80 | 289 | 311 | .03 → .03 |
| Left oblique | .73 → .81 | 281 | 361 | .43 → .55 |

The oblique lower enamel appears in the wrong place despite nearly perfect area (74 vs 73 mm²). There is too much posterior enamel in front, insufficient exposed lower incisor at the low camera, excessive opening on both obliques and a missing profile. The low camera sees a lobed tongue. The upper teeth hardly change. Inspect the clay and label plates together. The comparison with `rayglide1` has 39 better measurements, 11 worse, 376 stable and 136 unmeasured, including the unchanged smile control. These are training views. Fit lips, jaws and oral contents together before transferring. The aperture and tongue estimates partly share their classifier, so do not treat them as independent votes.

## Replay

[Offline environment](README.md) with the private receipts. 12.48 s for generation and first reload, 18.55 and 119.14 s for the two contact runs, 74.81 s for swept light, 7.87 s for the report. $0. No new service, model or licence.

```sh
$p -m unittest tests/test_articulator.py tests/test_cast_lingual.py tests/test_jaw_translation.py
$p $s/vowel.py glide1 newblade
for level in 0 2
do
  $p proof/100-cast/articulation100.py --label newblade --level "$level" --extra
done
$p proof/100-cast/motion_arc.py --label newblade --level 1 --steps 16 --movie 500 --states rest aa bite aa smile aa ee aa oo aa sad rest
$p $s/mouth.py newblade raynewblade --actions smile aa
$p $s/compare_mouth.py rayglide1 raynewblade newblade aa/right45 aa/low --w 320
$p $s/history.py publish testblade raynewblade --before rayglide1 --gate
```

Keep the signed reports in `.cache/review101`. The animation lives with the master, for example `.cache/sculpt98/nessa/blade4/acting_motion1.mp4`. Source split and licence limitations in [acquisition notes](ACQUISITION.md).
