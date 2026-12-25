# Test the camera before moving tissue

25 December 2026. **The earlier similarity registration made rigid matches worse for all eleven comparable expression edits of the two development heads.** The side view of the first smile is the clearest example. On 99 spatially excluded points, median displacement on the original pixels is 0.041 nominal mm. The prior correction moves it to 2.549 mm. A second detector's 103 matches give 0.172 and 3.45 mm. These measurements concern [the transfer fixtures](../101-alignment/TRANSFER.md). Nessa's [separate tooth evidence](../101-alignment/RIGID_DRIFT.md) already used a different registration.

## Why this matters

The previous method assumes a set of corners of the eyes, bridge and outer head landmarks remain fixed. Detector motion and expression can change these points. A small roll error moves near and far eyes in opposite directions. The original registration accepted up to several mm of discrepancy. A [comparison of lid openings](aperture105.py) showed a 5.29 mm opening at the right eye of a turned smile, close to the 5.62 mm target, but both margins sat about 1.94 mm low. Even perfect matching of the scalar opening would miss it.

Before any 3D fit, take the right outer canthus in the frontal smile, trace the line of possible matches in the second camera over **all depths**, and compare its height at the observed x coordinate. The miss is 1.77 mm direct and 1.81 mm when detecting after reflection. In the unchanged images with the same neutral cameras the mismatch is 1.31 and 1.40 mm. Accounting for independently fitted head motion in both exposures gives 0.51 and 0.56 mm. Some error is present even in the neutral views. Strong agreement in one crop cannot identify the correct camera or the underlying surface.

## Independent measurements

[Cache two-way RoMa v2 fields](fields105.py) on each approved same-angle pair and its mirror. The two neutral pairs across angles are cached separately. Caches include file digests, pinned local model versions and the sampling grid. This is the same [research-only matcher with DINOv3](../102-bearings/README.md), under the same access and redistribution restrictions. No provider, downloads or new inputs. Raw fields and derived descriptors stay local.

[Lift matched points](rigid105.py) through the old neutral cage's subdivision limit. Use a fixed region on the top of the head, lateral cranium and a narrow strip at the bridge. Require two-way confidence, a short return trip, no local fold, repeat within four native pixels after reflection, and a margin inside the subject. Thin by image cells. Hold out a quarter of the spatial blocks. Fit one [six-parameter camera change](../../pipeline/inspection/head_motion.py) jointly to the remaining sites. Test on a different spatial split without the bridge. Check the same motions against mutual SIFT descriptors. Exclude both eyes and mouth from fitting. On B some anchors lie on hair, which can move. Both the depth approximation and the generated edits limit this test. Camera error, source change and detector error can all coexist.

[Check the unaltered image first](guard105.py). Record the original landmark transform's cost on identical samples. The development guard prefers a stationary camera when **both** splits have raw median ≤0.15 and p90 ≤0.42 mm. A corrected camera requires ≥12 held points on both, median gain ≥0.15, final median ≤0.38 and p90 ≤0.95 mm without losing the tail or descriptor support. See `choose` for the full check. The independent features must include at least eight pairs and ≥60% within one mm. These provisional thresholds select a candidate for downstream testing. Never use them to certify a particular tooth. Run `--gate` before using this evidence for automated acceptance. Existing archived study inputs are unchanged.

| Subject and view | Open vowel | Raised brow | Smile |
| --- | --- | --- | --- |
| A front | Corrected | Regression | Ambiguous |
| A turn | Stationary | Stationary | Ambiguous |
| B front | Corrected | Corrected | Unverified |
| B turn | Stationary | Stationary | Earlier rejection |

For A's turned smile the two raw medians are excellent but the no-bridge p90 is 0.562 mm. Keep this case unresolved. B's turned smile was excluded before running the estimator. This is a conservative, exploratory diagnostic across already seen subjects. No holdout result is claimed.

## Offline replay

Start with the [local environment](README.md#reproduce), the two development directories from [101](../101-alignment/TRANSFER.md) and [pinned RoMa setup](../102-bearings/README.md#offline-replay). Choose new labels for new reports. The first call reuses verified fields. It is the only one requiring the local model. Inspect `.cache/review105/anchors*/fixture*.jpg` for the actual spatial distribution of fit and test points.

```sh
export PYTORCH_ENABLE_MPS_FALLBACK=1
$p -m unittest tests/test_head_motion.py tests/test_rigid_drift.py tests/test_pivot_frame.py
$p $s/fields105.py fixedmotion1
$p $s/rigid105.py anchors1
$p $s/rigid105.py anchors2 --unwarp
$p $s/rigid105.py anchors3 --unwarp --mode bone --fold 1
$p $s/guard105.py protect1 --gate  # expected exit 2, five unresolved
```

The local Mac GPU took 89.68 s including model loading for 26 cached fields. The three checks took 8.73, 5.27 and 5.00 s. A second replay with the same fields produced identical camera reports, images and decisions in 5.47, 5.76 and 6.00 s. No paid work, rentals or new captures.
