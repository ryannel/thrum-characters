# Registration failure on the first new cohort

Sanaa and Lev received the same two recipe files as the five development heads. The [first run](../checks/runs/holdout/sanaa-failed.txt) stopped on Sanaa before fitting or exporting a head. Lev loaded the same way as the five prior cases. This counts as a failure of the original script. The generation, maps, camera fits, limits and solver settings remain fixed for the retry.

The [reproduction](../../../tests/test_scaffold_crop.py) uses two disjoint quads. One is outside the observation cut. Its movement changes the indices of an unmoved, visible quad. The original loader [fails this test](../checks/runs/holdout/crop-before.txt). The other tests require rejection of changed triangles, cut plane and geometry.

The camera preparation selects the subdivision support on the original body. It subdivides the fitted positions on that support and keeps the triangles above the neck cut. Reloading used to select the subdivision support a second time on the fitted body. This could change vertex numbering even below the cut. For Sanaa the second selection contains 3,646 vertices instead of 3,644. The indexed coordinates of the 27,307 retained triangles match exactly. The vertex numbers fail the saved hash.

The [seven input checks](crop-before.json) show that every saved cut reproduces when using the original support and the fitted positions. The check compares all three coordinates at every corner, in triangle order. The intended fix is limited to the reload operation. The original index, camera, cut plane, source and geometry checks stay enabled.

## Replay plan

Preserve the [original source identifiers](source-before.json), failed run and both reviewed plates. Count the initial failure explicitly. Retry Sanaa only after reproducing the stored comparison hash, with no exception based on coordinate proximity. Verify the corrected loader on all seven cases. Run Lev with both loader versions and compare the actual GLBs and all native camera measurements for each stage. The changed file is part of the version hash even though it runs before the first fit. Report new hashes separately and keep the original exports.

```sh
THRUM_OFFLINE=1 .venv/bin/python -m unittest tests/test_scaffold_crop.py
THRUM_OFFLINE=1 .venv/bin/python proof/80-surface/scaffold_audit.py orla arun ivar mara ren sanaa lev --out proof/80-surface/holdout/crop-after.json
```

