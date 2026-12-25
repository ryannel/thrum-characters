# Subframe motion and exported geometry

25 December 2026. **A straight interpolation of two valid meshes crosses the gum.** The skin surface on the live rig travels on a slightly different path. In the [full take](../105-eyes/MASTERS.md) the only failure in 645 swept intervals was the coarse cage between frames 55 and 56, starting at zero. It is far too small to explain the visible profile mismatch.

[Reopen the rigs and reproduce the sweep](trajectory106.py). Evaluate at 33 evenly spaced control settings. Compare them to the same fractions between the two endpoint meshes with a fixed triangulation. Trace the twelve flagged skin and upper gum triangle pairs by evaluating their separating axes on a finer grid of 4,097 points.

* On both `slip3` and `corneas2`, the straight path registers an intersection between samples 16 and 17. Even all 33 static checks miss the event. The independent grid detects 74 negative values from 0.51245 to 0.53027. The worst separation is −0.000379 mm. This is a numerical witness along a separating axis on these meshes. It is not a measurement of physical compression.
* Maximum separation between rig and linear motion on the inspected oral region is 0.02531 mm, or 0.00824 mm for vertices of the suspect triangles. All 32 shorter sweeps through the rig samples pass. Using just one extra evaluated midpoint suffices in this case. On `travel1` all tested paths pass even without that point.
* Subdivision cannot resolve a bad endpoint. Reject a bad rig state directly. For a clear rig with bad interpolation, check subdivision against the **decoded file** before claiming resolution. The comparison above only simulates the interpolation.

Use the [local replay environment](../105-eyes/README.md#reproduce) with the same private inputs. No service cost. The first 32-step run took 23.19 s. A 16-step localization took 16.64 s and the full 32-step rerun with fine localization took 23.35 s.

```sh
export PYTHONPATH=proof/106-articulation:$PYTHONPATH
mkdir -p .cache/review106
$p proof/106-articulation/trajectory106.py gum3 corneas2 slip3 travel1
```
