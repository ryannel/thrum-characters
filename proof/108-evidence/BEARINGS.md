# Can these edges belong to one mouth?

25 December 2026. **No single depth explains the tested lower AA patch as visible enamel in both front and low views under these registrations.** The corresponding tests pass for the upper AA edge and lower EE edge on the C7 cameras. A lip or tongue can hide enamel. The result challenges a shared *observation*, and does not by itself identify an incorrect image. The five smiles are still useful. We found no comparable evidence to discard one.

[Open vowel](../../.cache/review108/shared2/aa_lower_teeth.png) · [Narrow vowel](../../.cache/review108/shared2/ee_lower_teeth.png) · [Held-out turns on photographs and a control](../../.cache/review108/edges1/aa.png) · [Smile](../../.cache/review108/edges1/smile.png). In the first two plates, yellow shows the full possible region from the image measurements. The points in front and low use one common depth per right-turn pixel, chosen to minimise the larger of the two misses. Green means a match exists. Pink means even a favourable bound misses the tolerance. The last two plates use a different experiment. White is a prediction from only the front and low edges.

## First trace the causal chain

On the open vowel in the turn there were 2,235 confident lower-enamel rays. In the [trial](PROFILE.md), 1,690 could reach lower teeth with the rest of the head removed. All 1,690 hit template ranks 4 through 7. Only 86 already reached a visible tooth. Of the remainder the tongue blocked 1,601 and skin three. Median separation across the 1,690 was 30.84 mm. Moving the tongue aside could show those posterior teeth. It would provide no evidence that these are the right teeth.

An isolated jaw sweep uses the 41 measurements of the actual jaw control plus the posed value. The arch is rigid in each. Score the fraction of confident image rays covered by any lower tooth before occlusion. Require at least 4 mm². The C7 AA fit rises from 0.661 to 0.964 at 0.725 opening instead of 0.94. Withhold the front and the fitted opening drops to 0.65, decreasing coverage in the omitted view from 0.742 to 0.732. Changing lens trials shifts the overall optimum to 0.675 or 0.55. On EE the nominal best fit closes the jaw entirely. But even using perfect visible labels from the rig itself, EE openings from zero to the true 0.246 give indistinguishable support within 0.02. **Do not choose articulation from positive coverage alone.**

## Predict a third angle before using a mesh

1. Reuse the two readings of each reference from [the image study](../107-occlusion/RESPONSE.md). Locate upper edges on native brightness drops near upper enamel and reverse the vertical direction for lower edges. Require support for search radii of 5, 9 and 13 pixels and blur scales of 0.8, 1.35 and 2.1 respectively. Require agreement within 4 pixels. Split at breaks above 4 columns or 8 rows and retain at least 10 samples per run. Omit the disputed left AA labels. No tooth number participates in the image reconstruction.
2. [Cross a ray from each front sample](../../pipeline/inspection/edge_triangulation.py) with the observed low-angle segments in homogeneous coordinates. Work within 52 mm of the original arch centre. Reject multiple depths and projected normal speeds below 0.25 pixels per mm. Do not extrapolate into occlusions. Project the retained points into the turn and both available profiles. Compare each observed height to the most favourable predicted height within 0.48 mm laterally. Also retain a 0.16 mm test. Motion of the apparent edge over a curved tooth limits this inference.
3. Repeat with exact masks of the six front teeth per arch on a rigid trial, then with whatever portion of those six the entire head exposes. Hold the geometry fixed and alter the assumed calibration. Inject 4 mm at the comparison view only. Check both false alarms and sensitivity.

| Withheld right turn, fitted mm | C7 | C1 | Historical |
| --- | ---: | ---: | ---: |
| AA upper edge | +0.68 | −0.17 | +1.14 |
| AA first lower segment, 24 samples | +4.26 | +3.40 | +5.50 |
| AA second lower segment, 30–31 samples | +8.75 | +7.66 | +9.32 |
| EE lower edge | +0.85 | +0.09 | +1.70 |

These are median signed errors, positive down. On known visible AA lower teeth and the correct C7 calibration, 77 comparable samples gave +0.014 mm median signed error, 0.055 mm median absolute error and 1.05 mm p90. The injection gave +3.91 mm. Across the nine generating and assumed calibration combinations, unmodified medians spanned −1.79 to +2.05 mm. These controls illustrate sensitivity. They cannot bound the real camera error. On the smile, median absolute upper errors were 0.65, 0.96 and 0.28 mm on the turn and right and left profiles under C7, with 125 of 146, 58 of 113 and 52 of 96 observed samples compared. Distinct from the [rigid discrepancies across expressions](../102-bearings/ENAMEL.md).

## Allow any tooth and any part of the crown

[Probe](../../pipeline/inspection/shared_support.py) a ray through a pixel just inside each edge on the right turn. Ask how closely one point on that ray could simultaneously project to *any* possible tooth in the corresponding arch in front and low. Allow 64 mm either way along the ray about its closest approach to the common oral centre. Do not move one picture or depend on a particular rig, depth map, rank, radius of curvature or apparent crest in the comparison. A nearby centre provides an upper bound on the best attainable error. For a lower bound, allow half a pixel diagonal and the maximum projected travel between samples. Projective speed along a 3D line has a constant numerator over a squared linear denominator, so its maximum is at an endpoint in front of the camera. The unit tests include two views individually compatible at disjoint depths.

At 0.64 mm inside the edge under C7, all 24 first-segment pixels were in the confident core. Individually each ray could approach either view. At one depth **none** could be within 0.48 mm in both. The median lower bound was 2.23 mm and the smallest was 2.02 mm on the finer sweep. This segment still failed at 0.32 and 1.28 mm inside the edge and at the two alternate camera sets. The higher second segment also failed, but just 11 of its 31 samples were in the core at 0.64 mm. Do not silently merge it with the first. On C7, all 67 upper AA, 84 lower EE and 67 upper EE samples had a feasible joint depth at the main offset. For the upper smile, 145 of 146 had support, one was undecided. Some of these conclusions change under C1.

On the exact isolated lower arch, all 329 AA rays had a feasible depth. An artificial 4 mm shift eliminated 216. With the actual lips and tongue, **27 of 77** visible right-turn samples failed despite perfectly consistent geometry. Therefore a failed match cannot alone certify an image-generation error. The solver must distinguish unobserved, incompatible under joint visibility, and physically impossible. Keep this AA patch out of hard shared-point constraints. Preserve it for an explicit occlusion test.

## Offline replay

Use [the environment](README.md#offline-replay) and [the trial](PROFILE.md). Use fresh tags where caches already exist. `edges1` under `.cache/review108` here is an analysis. The Blender file lives under `.cache/sculpt98/nessa`.

```sh
$p -m unittest tests/test_edge_triangulation.py tests/test_shared_support.py
$p $s/jaw108.py rigid1
$p $s/triang108.py edges1
$p $s/triang108.py edges2 --control cam_inspect1c1
$p $s/triang108.py edges3 --control recorded
$p $s/shared108.py shared1
$p $s/shared108.py shared2 --spacing .04
```

Nine tests. Jaw sweep 8.49 s, edge tests 3.10, 2.97 and 3.10 s. Joint visibility test 39.35 s and 101.98 s at 0.125 and 0.04 mm. Private offline development without a new image, provider expense, GPU or licence change. The three cameras are sensitivity tests, the samples are correlated, and this is one development actor.
