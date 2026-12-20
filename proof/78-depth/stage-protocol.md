# Attribution at the measured section

[Study](README.md) · [Earlier forehead intervention](response.md) · [Commands](reproduction.md)

Both people have already been examined. The following diagnostic uses the frozen solver, cameras, mask, limits and saved observations. Its purpose is to explain the earlier results. It cannot provide another independent identity for tuning.

## First update

Keep the standard ten-view settings and change only these inputs to the initial frontal update.

* Bypass skips the three iterations along those rays.
* Normals omits their range term.
* Ranges omits their tangent term.
* Early keeps the full first update and removes ranges from all later iterations.

Use the original off and ten trajectories unchanged. With frontal tangents present, the four combinations of early and late ranges are off, early, normals and ten. This separates bringing the first section closer to the data from keeping it there through the joint update. Check that the first update leaves both image coordinates unchanged. Read back the original and new GLBs using the same measurement. Keep the four independent depth and relief gates.

## Controlled depth change at the failure

The earlier two changes were distant from the ruler. Here vary the two frontal fields on the section itself. Their matching is deliberate. Leave the other nine directions, both sets of normals, the masks and all landmarks unchanged. This tests the influence of a pair of frontal observations in the presence of conflicting evidence.

Take the original ±21 mm chord and 19 mm offset below the pupil line. Place a Gaussian halfway between its centre and each endpoint. Set the standard deviation to the geometric mean of the existing 1.5 and 6 mm relief scales. Add both bumps in one run and subtract both in another. The amplitude of each is the existing absolute tolerance. Evaluate the function at pixel centres in both measured frontal cameras, on the packed and native grids. Truncate each Gaussian outside four standard deviations. Change only decoded ranges in memory after checking the original files. The code used for ordinary fitting receives no knowledge of the ruler or feature.

Compare the historical solver, its depth-disabled control, the new depth-disabled control and the four and ten configurations. Each control must export exactly the same bytes with and without the perturbation. Use raw outputs before the separate insert adjustment for all pairs. Validate the rigs and preserve the original assets. For the historical solver the usual internal depth and pose re-estimation remains enabled.

Report the original, positive and negative width, height and section over the same ten 0.2 mm rows. Estimate the signed displacement gain by projecting half the difference of the positive and negative depth profiles onto the known perturbation. Measure the effect on width separately. A gain of one for depth need not give a unit width response when the starting profiles differ. Report the even part of the response as a nonlinearity check. No new capture, camera adjustment for scoring or publication is part of this test.
