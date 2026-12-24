# Separate resting shape from motion before changing a lip

24 December 2026. **The starting shape is wrong. Some expression layers then undo a correct movement.** [Open the resting profile](http://127.0.0.1:5301/?study=livecrest2&case=smile%2Fleft) or [compare the two open vowel settings](http://127.0.0.1:5301/?study=livecrest2&case=aa%2Fleft&plate=detail). This test measures one visible crest independently of the visible height and numbering of the teeth. The earlier [band immediately above the row](PROFILE_ORIGIN.md) remains useful for how much the lip occludes the teeth. Its apparent location changes with the row. The crest on the outline can be higher.

## Follow the evidence back

* Read native photos and carry the [upper-head registration](SKULL.md) to a common profile crop. Do not realign the mouth. The detected neutral bridge landmark sets the search window only. Track a local peak for the tip of the nose, the first unambiguous upper lip peak and, at rest only, the lower lip and a forward-downward support point on the chin. Record the signed distance from the lip to the straight line joining the **resting** nose and chin. Positive means in front. Keep this line fixed as the mouth moves. Measure nose motion separately.
* Apply the same [estimator](../../pipeline/inspection/outline_motion.py) to light-background photos and silhouettes of all opaque geometry on the reloaded master. Check three smoothing widths, three chin directions and two nose search ranges. Missing or ambiguous geometry is insufficient. Vary projection with the five [fixed lens sets](PROFILE_ORIGIN.md). `--setting` is the same archived calibration for both sides of any later comparison. The settings probe sensitivity on correlated data. They are not independent samples or statistical confidence.
* Replay the exact rig, then deactivate just the expression's `Detail` key. This affects **all** shapes it drives. Also measure each actual key at the same vertex patches, compare against the evaluated cage and save the residual. A crest is an apparent feature. Its travel can differ from that of the material making up the lip as skin rolls. All numbers below are in nominal image mm except the explicit vertex measurements. No anatomical length was measured on a real person.

## Where the error first appeared

Same recorded lenses, common reference frame. The first rows are the smoothed limits of intermediate surfaces. The final rows use the actual Blender stack with its fitted detail.

| Neutral stage | Left upper lip | Right upper lip | Left lower lip |
| --- | ---: | ---: | ---: |
| Photo | −5.64 | −5.19 | −2.91 |
| Before the face fit, protected L2 | +0.54 | +0.60 | +1.81 |
| Head fit, concha3 L2 | −3.69 | −3.61 | −1.30 |
| After socket and face changes, orbitB L2 | −2.95 | −2.89 | −1.15 |
| Prelid L2 | −2.74 | −2.51 | −0.91 |
| Planes L2 | −2.64 | −2.47 | −0.89 |
| Planes L3 | −1.69 | −1.55 | −0.56 |
| Balanced L4 | −1.76 | −1.62 | −0.60 |
| Saved Blender stonebase L1 | −1.71 | −1.57 | −0.68 |
| Saved Blender teeth2 L1 | −1.77 | −1.61 | +0.42 |

The early fit recovers most of the starting difference. The [line relief prior](../../pipeline/harness/traced_relief.py) explicitly adds a rounded upper roll with a prescribed profile. Its stage introduces roughly another millimetre of forward projection at L3. The lower lip loses further ground at the `bound1` to `seatclean2` step, before individual crowns. Blender reopening is not where the L3 change originated. On `teeth2` L2 the complete camera trials give −1.91 to −1.62 on the left and −1.78 to −1.54 on the right. Absolute pose fidelity requires a check **after** high-resolution detail, clearance and all corrective passes.

## Which part of the movement is missing?

| Action | Observed rise | Sculpt rise | Observed retraction | Controls without Detail | Complete retraction |
| --- | ---: | ---: | ---: | ---: | ---: |
| Left smile | 8.16 | 5.60 | 2.14 | 1.07 | 4.82 |
| Right smile | 7.52 | 4.48 | 1.74 | 1.26 | 4.10 |
| Left bite | 8.64 | 5.76 | 2.16 | 0.95 | 2.09 |
| Left AA | 0.96 | 1.44 | −1.46 | −1.82 | 1.75 |
| Left EE | 3.36 | 1.60 | −0.36 | −0.18 | −0.61 |
| Left labial | 0.80 | 0.64 | −0.29 | −0.62 | −0.35 |

`teeth2` L2, recorded cameras. The left AA reversal persists in all five final camera trials (+1.05 through +1.75). It already exists before the tooth sculpt, on `rimclean1`. In the bite the upper lip retracts about the right amount but the nose also travels 2.09 mm back. Observed nose motion is 0.07 mm forward. An earlier nose-relative reading had hidden this. At the neutral nasal patch on the limit of the cage, the evaluated bite moves −1.95 mm in Z, with −2.01 from `Detail Bite` alone. On AA the total is −1.88 mm. `Detail Aa` contributes −3.44 and `Corrective response aa` restores 1.40. The old [silhouette fitter](../../pipeline/harness/profile_samples.py) starts its scan below the nose and uses rig neutral plus photographed **change**. This permits an inherited rest error and says little about tip motion. A missing constraint is not proof of the unique origin of the error.

## Offline replay

Use the [study environment](README.md#reproduce-the-first-comparison), [saved calibration](PROFILE_ORIGIN.md), and fresh tags. `origin_trace.py` accepts a sequence of saved construction stages under the same character and world frame. Uppercase legacy input labels are allowed for intermediate layers. The reports remain in the private study cache. This is a Nessa development investigation. No holdouts or provider calls, $0 additional cost.

```sh
$p -m unittest tests/test_outline_motion.py tests/test_profile_span.py
$p $s/outline_run.py margin3
$p $s/outline_run.py margin4 --level 2
$p $s/history.py publish livecrest2 margin4 --before margin3
$p $s/desk_check.py crestdesk --study livecrest2 --sample smile/left
$p $s/origin_trace.py spine2 --levels protected/2 concha3/2 orbitB/2 vent9/2 tone/2 prelid/2 planes/2 planes/3 balanced/2 balanced/3 balanced/4 --masters stonebase palate2 vd8a bound1 seatclean2 rimclean1
$p $s/outline_run.py margin5 --master rimclean1 --gate
```

21.71, 27.30 and 29.08 s for the two current runs and lineage. `--gate` exits 2 on missing measurements or a discrepancy above 1 nominal mm throughout the tested range on any final camera. This is a provisional triage threshold. Of 660 correlated resolution comparisons, 624 were stable, 11 improved, 3 regressed, 11 remained unmeasured, 11 became measurable. One camera failed complete coverage for the right smile. Reviewed all six poses, the two detail states, and the published desk in the browser. The first framing cut off the chin. A larger posterior crop was needed for complete chin support. The first lineage run rejected an uppercase historical input and was rerun with explicit validation of legacy layer names. No baseline overwritten.
