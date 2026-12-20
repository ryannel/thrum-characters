# Steep slopes and true visibility changes

[Study](README.md) · [Five samples](orla/ridge.jpg) · [Original discontinuity rows](../../pipeline/depth/occlusion.py)

The earlier observations and results are known. This is a follow-up to a visible error on the saved Orla export. All references, poses, observations, masks, shaping settings, tolerances, denominators and motion checks stay as in the original comparison. No capture is needed.

1. Trace the unmodified normal equations on the original solved trajectory. At each step, decompose the linear proposal on five fixed detector sites at the bridge and above the ear. Report the later, nonlinear effects separately. Reproduce the original GLB exactly.
2. Walk every scan segment used by the depth-jump rows through the projected triangles. Only call a segment continuous if the triangles can be traversed in order all the way to the actual second hit. Leave folds, open boundaries, numerical ties, non-manifold ambiguities and other occluding sheets active. Independently check an influential continuous example by intersecting the detector segment with all projected triangles over the interval.
3. Recompute the same linear proposal after subtracting the continuous rows from both sides of the equations at each original iterate. This is a one-step sensitivity check. Separately refit with the same change from the first update onwards. Keep every absolute depth row, normal, silhouette and score. This is the only change. Compare the signed five-pixel heights, original width and projection, true exported main camera performance, local regressions and coverage. Repeat on the second person and the two one-portrait tests if the problem occurs on the original trajectory.
4. Check a steep sheet and an actual occlusion with the same pair of detector depths. The first must lose its spurious lateral term and the second must keep it. The original controller and acceptance tests must still pass the clean representable case.

A sharp crease can involve several incompatible measurements. The diagnosis here concerns a lateral pressure that assumes a visibility boundary. Removing that pressure need not resolve all other shape errors. No output is promoted by this experiment.
