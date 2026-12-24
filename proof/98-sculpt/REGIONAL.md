# Do higher resolution 3D predictions make the knees more accurate?

24 December 2026. Test the same [local TRELLIS.2 port](../91-ovoxel/README.md) with a crop from a little above both knees to the toes. Each crop is a different fitting view of E. Only retain connected components containing a knee and reject any window with coverage. Reuse the [integration tests](GUIDES.md) and measure the same reference on the same anatomical support. Source files and fitted camera transforms remain unchanged.

## Measurements

| Source | Vertices | Boundary / nonmanifold edges | Aligned mean plane residual, mm | Sites above correspondence threshold | Condition / coarse / latent / decode, s |
|---|---:|---:|---:|---:|---|
| Front 512 | 612,384 | 32,866 / 80,398 | 7.289 | 85.0% | 26.7 / 169.5 / 71.0 / 40.3 |
| Rear 512 | 711,797 | 18,937 / 32,174 | 7.780 | 89.5% | 0.3 / 144.4 / 48.1 / 39.9 |
| Front oblique 512 | 758,824 | 80,875 / 363,986 | 3.204 | 55.0% | 0.3 / 143.3 / 52.3 / 48.2 |
| Same oblique 1024 | 1,822,097 | 142,241 / 42,387 | 3.229 | 95.2% | 7.1 / 213.1 / 409.4 / 212.9 |

Check `solid/*/input.png`, `solid/*/audit.jpg` and `shank/registration.jpg`. The rear input shows heels. All four outputs have toes facing forward. The inferred foot headings ranged from −0.36° to +0.38°. Always resolve canonical yaw before registering the volume. The simple estimator assumes a lower leg pair with both feet visible. The plane error is the final weighted iteration of a robust single similarity fit to the lower cage. It can ignore badly misplaced geometry. Correspondence threshold is 0.35 after nonrigid matching. Neither number establishes that the local shapes are correct.

The 512 front and back are conspicuously faceted. Both oblique versions have surface holes. At 1024 the ankles are cleaner and the knees have an especially coarse dimpled pattern. The larger input also uses different conditioning and flow. No generated triangles or textures enter the master.

Direct 31 / 5.5 mm band transfer increased the absolute brightness residual at the knee by 59%, 57% and 31% for the three smaller solids, and 59% for the large one. The 512 oblique alone increased average knee normal error by 6.1%. Reject the direct copies. Instead supply all three 512 candidates as small local directions alongside the four earlier guides. In each omitted-camera test, also remove the entire corresponding generated direction from the fit. Under this stronger test the best knee and ankle errors relative to the incoming body were .9808 and .9867, versus .9820 and 1.0018 before introducing the 3D directions. The shin was worse, so gets no direct gain. At 1024 the single new direction gives .9828 and .9981. These are selection scores on a surface originally derived from all six views. No independent subject or causal advantage for 512 is established.

Keep the guarded three-source mix `shankGuard/together` as `united` for the next trial. Its 90th percentiles are 0.126 mm and 0.098 mm at knee and ankle. Changes are subtle under the three camera checks in `review/anatomy-leg-*.jpg`. Estimated angle differences are small in both directions. The higher resolution prediction supplied no clear reason to replace it. The joint and face checks must be repeated after this stage. All inference ran offline on the local Mac. No external service charge or GPU rental.

## Replay

Use the [study environment](README.md) with the pinned [3D weights and runtime](FUSION.md). `solid.py` verifies its stage receipts before reusing a cache. Do not mix 512 and 1024 predictions in the same folder. The first two comparisons omit only lighting to document the weaker test. The next comparison disables the associated shape direction as well.

```sh
$p $s/solid.py lower lowerBack lowerTurn --size 512
$p $s/prior.py lower lowerBack lowerTurn
$p $s/regional_solid.py --label shank
$p $s/regional_solid.py --label tibia --solids shank --light-only
$p $s/regional_solid.py --label fibula --solids shank --light-only --width 31 --denoise 5.5 --cap 3.5
$p $s/regional_solid.py --label shankGuard --solids shank --width 31 --denoise 5.5 --cap 3.5
$p $s/patch_stack.py --label united --patch shankGuard --key together --index trial
$p $s/anatomy_review.py indicated united --labels Current Combined --parts knees calves --views left45 right rear --tag anatomy-leg --level 2 --lights -52 --width 1590
$p $s/solid.py lowerTurn --size 1024
$p $s/prior.py lowerTurn --size 1024
$p $s/regional_solid.py --label shankHi --size 1024 --views lowerTurn
$p $s/regional_solid.py --label compareHi --solids shankHi --width 31 --denoise 5.5 --cap 3.5
$p $s/regional_solid.py --label compareFine --solids shankHi
$p -m unittest tests/test_sculpt_anatomical.py tests/test_sculpt_infill.py
```

Registration and its gallery took 9.56 and 5.29 s for the two banks. The guarded fit took 19.37 s, the finer two fits 14.54 and 14.41 s. The complete hierarchy took 11.61 s.
