# Follow the lip margin from closure to speech

24–25 December 2026. Development on Nessa. No new observations, rental, or spend. Start with [the first failure](SEAL.md) and the [contour study](../101-alignment/CONTOUR.md). The saved result is `.cache/sculpt98/nessa/liproll12/Nessa.blend`. Open the [comparison from below](http://127.0.0.1:5301/?study=lipseal12&case=rest%2Flow_l2). The regressed lip profile, fine striation, gum exposure in the smile and speech shape remain open. No holdout claim.

## What changed

One editable shape rotates a short length of the wet margin around a smoothed curve through the two lip rims. The upper and lower rings have different knot counts. Sample them at common lateral positions, without pairing indices. The trial uses an 82° maximum local turn, 5 mm radial support and 0.72 compression at its centre. This is a geometric prior. These values do not describe the rotation of a muscle. The second editable shape changes the path during release. The rigid jaw, tongue and crowns do not move in either shape.

For each of 45 sections across the central 84% of the width, measure two distinct distances in mm.

* Intersect each marked triangle with a sagittal plane through the actual mouth. Keep barycentric weights on both segments. Find the closest two points. Report the resulting **in-plane** separation. Oblique contact, other parts of the lining and the corners require additional checks.
* Project both sections in 181 directions at one-degree intervals. A positive maximum gap means the two patches admit a straight line in this section. A negative result means overlapping projections. Neither establishes physical interpenetration. Check full 3D sightlines and triangle crossings independently.

The [geometry code](../../pipeline/inspection/tissue_gap.py) includes the case where rotation alone hides a constant gap. [Pressure fitting](press_fit.py) pulls the surfaces toward a short separation, adds projected overlap in the most open directions, keeps separation constraints and limits changes of local shape. The same field serves all closed poses. Use the actual section width of each expression. At evaluation, share the first asset's stations across revisions. The planes are approximate. Always evaluate the installed mesh.

## Trials

* Simply pushing both sides together by 0.86 mm blocked the light but caused 161 cage and 492 second-level crossing pairs. A plane through two rows left a sliver. Moving vertices along the image boundary incurred large lateral changes. All rejected.
* A static twist interfered with 39 of 209 cage poses. Release clearance must include the first third of each movement. A linear falloff still failed on eleven early samples. The half-angle approximation failed on eight. [The path fitter](roll_fit.py) adjusts this middle field, lifting crossed triangle pairs through the subdivision stencils to constraints on editable points. Both endpoints stay fixed.
* `wetarc1` at 73° missed the commissure in 5 of 120 closed checks. Changing the support taper from 1.04 to 1.08 times the half-span cleared the last corner in `wetarc2`. On `liproll2`, all 120 passed. Another **63 of 432** more extreme camera checks failed, all looking up at 40° or 48°. This revealed a channel through the rolled margin.
* `wetarc3` tightened the tissue but crossed at cheek puff. Respect other actuators as well as the reference states. Freezing separation planes before rotation opened a different channel. `liproll4` failed 9 of 40 original and 58 of 144 additional checks at level one. Using an angularly closer verified surface as the witness reduced this considerably. Retain the overlapping witness pairs through subsequent solves. Test both 82° and 90°. The 82° candidate required smaller peak edits and had smaller median separation on the first smoothed level.
* `wetarc10` drives the closed shape with `w = max(0, 1 - 2.2 * a)^1.5`. Here `a` is the maximum of zero, the sum of open performance keys and individual excess over closed control ranges. The path shape uses `4w(1-w)`. It peaks at 0.763 mm on the cage. A smoothstep at both ends had required a 4.34 mm correction in the earlier untracked solve, including the first few percent of jaw travel. Measure speed through the switch. Zero slope at the end of release does not remove every possible kink at changes in the dominant control.
* `liproll10` revealed a discrepancy in Blender. At 17% slide the middle weight was 1 instead of 0.99991135. Increasing slider range did nothing. Clearing the default identity F-curve points on the **new** drivers gave 0.99991137 on reload. `liproll12` stores these direct drivers and retains the original analytical tolerance. `--legacy-curve` replays the prior setup.

## Checks

| Reopened master | Original and five supplemental bearings, 120 tests | Additional bearings, 432 tests | Rest gap at level one, median | Widest section |
| --- | ---: | ---: | ---: | ---: |
| contour3 | 54 visible | — | 0.84 | 1.04 |
| liproll2 | 0 visible | 63 visible | 0.60 | 0.83 |
| liproll10 | 0 visible | 0 visible | 0.31 | 0.60 |
| liproll12 | 0 visible | 0 visible | same two fields | same two fields |

These are separate action, view and subdivision tuples. The first test uses five reference cameras and five independent ones. The second uses six yaws and six pitches. The same four prescribed closed states and levels 0/1/2 are used throughout, sampling at 0.06 mm. See `.cache/review102/firstcuts2/l1_rest_22.png` for the three sections and `sealed12.png` for the photographic comparison. The gap is still measurable. No claim of watertight physical contact. The lining estimate is excluded from the failure count.

The original 432 motion samples, including early departure, passed the live and fixed triangle checks at all three resolutions in `realroll12`. The reopened six open performance targets were unchanged at the sampled endpoints. In `.cache/review101/livepose12/orbit.mp4`, all 130 relit frames were reviewed. No sampled collisions, but the mouth still looks too smooth. Maximum regional lip speed over the opening smile was 68.38 mm/s versus 67.32 before. The largest measured local stretch on the speech sequence went **up** from 3.35 to 3.61 and smile compression from a minimum ratio of 0.23 to 0.18. Endpoints measured from a different neutral can change these ratios even if the endpoint is identical. This is a useful candidate for closure, not acceptance of the motion.

A further 394 samples outside the fitted grid found two incisor conflicts and one lip fold on both `contour3` and `liproll12`. They occur at 45.5 and 54 percent of the forward slide and 81 percent of funnel. The two topology policies agree. `closed_stack.py --interleave` correctly refuses to issue a clean training receipt on this baseline. Keep `roll_audit.py --interleave` for the full diagnostic. Recheck these paths independently.

## Offline replay

Use [the environment](README.md) with trusted local inputs and fresh run names. The viewer command writes a local index. The last two audit commands deliberately return 2 after storing the failures.

```sh
$p -m unittest tests/test_lip_roll.py tests/test_tissue_gap.py tests/test_seal_visibility.py
$p $s/closed_stack.py fullmouth1 --complete --master contour3
$p $s/roll_fit.py wetarc2 --levels 0 1 --end 1.08
$p $s/roll_master.py liproll2 --fit wetarc2 --legacy-curve
$p $s/roll_fit.py wetarc10 --levels 0 1 --end 1.08 --angle 82 --pressure --follow --track --exponent 1.5 --rate 2.2 --overlap .055
$p $s/roll_master.py liproll10 --fit wetarc10 --legacy-curve
$p $s/roll_master.py liproll12 --fit wetarc10
$p $s/roll_audit.py liproll12 realroll12 --gate
for level in 0 1 2
do
  $p $s/seal_check.py originalrolll$level contour3 --level $level --all-states --stress --step .06
  $p $s/seal_check.py round12l$level liproll12 --level $level --all-states --stress --step .06 --gate
done
$p $s/seal_angles.py sidearc1 liproll2
$p $s/seal_angles.py sidearc12 liproll12 --gate
$p $s/seal_slice.py firstcuts2 contour3 liproll2 liproll10
$p proof/101-alignment/passage.py liproll12 livepose12 --level 2 --size 608
$p $s/seal_view.py originalseal1 contour3 originalrolll0 originalrolll1 originalrolll2 --movie livepose3
$p $s/seal_view.py pressmaster12 liproll12 round12l0 round12l1 round12l2 --movie livepose12
$p $s/seal_view.py sealed12 originalseal1 pressmaster12 --summary
$p proof/101-alignment/history.py publish lipseal12 pressmaster12 --before originalseal1
$p $s/roll_audit.py contour3 intercheck0 --levels 0 --interleave --gate
$p $s/roll_audit.py liproll12 intercheck12 --levels 0 --interleave --gate
```

Seconds on this machine, including concurrent work. Source sampling 27.51 / 159.33 / 351.68. Wetarc2 30.94. Wetarc10 43.40. Install and reopen liproll12 16.47. Live audit 330.90. First camera set 13.61 / 15.17 / 21.44. Extreme grid 105.81. Sections 63.59. Movie 158.56. Extra cage tests 29.56 and 26.33. No generation or transfer test in this experiment.
