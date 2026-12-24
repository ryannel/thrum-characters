# Nessa · finger spacing before fine relief

The first reloaded hand looked acceptable from a distance. In the actual left-hand topology, the third and fourth fingers intersected near the proximal joints. No contacts on the right. The overlap appeared *after* fitting depth and normals on the second refinement. Clearing only the starting cage gave false confidence.

| Check on the left | Standard cap fit | With the shared correction |
|---|---:|---:|
| L2 cut on the Catmull–Clark limit | 78 | 0 |
| L4 prior to volume accents | 396 | 0 |
| L4 with pad and knuckle relief | 526 | 0 |
| L4 with palmar lines | 526 | 0 |

Counts are pairs of non-adjacent triangles. They do not measure separate defects or clearance. The standard L2 cage itself had 126 pairs. The new L4 hand panels have 437,409 and 432,289 vertices. Minimum sampled signed area ratios with detail were 0.886 and 0.749 on the respective patches. The largest base changes at levels 0/1/2 were 0.284/0.234/0.330 mm left, 0.432/0.045/0.066 mm right. Frontal normal differences on the final pass finished at 10.98° and 12.16° compared with 10.98° and 12.16° before the change. The fingers now separate under a turn. Tendons still look very soft, and the palmar creases need independent checks. Nail and knuckle shape remains strongly influenced by the template.

## Method

After transferring the joints and fitting cap-preserving depth and normal detail, apply a small base correction at each level. Alternate between the skin by itself and a prospective knuckle and tendon field at 1.35 times strength. Use the same undeformed parent as the material reference. A two-layer correction preserves the option to remove the sculpt detail later. Reject unresolved pairs. Re-evaluate the exact high-resolution detail after subdivision because this estimate cannot bound every subsequent layer. The compact unit test deliberately pushes a corner of one closed shell through a second one. Use the same settings on both hands.

Private comparisons below `.cache/sculpt98/nessa` are `cap` and `protected` for displacement, `crease4` and `creaseSafe` for close-ups. The earlier overview cameras had cut off some fingertips on a body with a different arm span. Centre them from each hand's joints. The adaptive view has no effect on measurements.

```sh
export THRUM_OFFLINE=1 THRUM_SCULPT_SET=nessa PYTHONPATH="$PWD/pipeline"
p=.venv/bin/python
s=proof/98-sculpt
$p $s/palms.py --mode cap --label cap
$p $s/hand_folds.py --label crease4 --level 4
$p $s/palms.py --mode cap --label protected --protect
$p $s/hand_folds.py --label creaseSafe --source protected --level 4
$p -m unittest tests/test_cast_guard.py
```

On this machine the two palm fits took 12.3 and 15.3 seconds respectively. All four guard tests passed. No additional inference fees. This is a development result for neutral hands. Grasping, close-up correspondence and cross-character transfer still need tests.
