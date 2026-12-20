# Which intervals could fit every other outline?

[Study](README.md) · [Test design](cells-protocol.md) · [Original bound](bounds.md) · [Convex check](outline-test.md) · [New portrait](reproduction.md#a-new-portrait)

Every pixel in the two saved profile-tip windows admits a point inside the other outlines when given complete freedom in depth. Constrain just its own depth, and the same test rules out **25,781 of 31,293** on Orla and **13,945 of 13,945** on Arun. No other depth image enters this test. Most of those failures appear when the four oblique outlines enter.

This result and the [frontal range bound](bounds.md) ask different questions. The earlier bound uses the actual depth at the front. That test rules out every saved profile-tip pixel on both people. Here the witness cameras supply only silhouettes. All conclusions depend on the calibrated poses and complete common framing. A failed interval can be a range, pose, crop, segmentation or identity error.

![Orla profile intervals with four, eight and ten cameras](orla/cells.jpg)

## What the extra views tell us

Each row sums both profile windows. Counts show how many rays have an admissible position when free but none within their own measured interval. The last column also requires an admissible free position with only the sampling allowance.

| Person | Sheet | Valid | Main | Level ring | All ten | Sampling only |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Orla | [saved](orla/saved-cells.json) | 31,293 | 2,894 | 25,781 | 25,781 | 25,781 |
| Orla | [direct](orla/direct-cells.json) | 33,980 | 5,938 | 26,821 | 33,111 | 33,111 |
| Arun | [saved](arun/saved-cells.json) | 13,945 | 613 | 13,945 | 13,945 | 13,936 |
| Arun | [direct](arun/direct-cells.json) | 15,358 | 1,522 | 15,311 | 15,311 | 14,982 |

On the replacement Orla right profile, the poles add 6,290 rejected ranges. They add none in the other three pairs. This measures the ability to expose a contradiction. It does not show which observation is accurate.

![Arun profile intervals on both sheets](arun/cells.jpg)

## What survives export

The four input sets contain 120,874,358 interior centres across 42 cameras. 157,625 have no source range. Of 120,716,733 measured rays, 4,407,623 cannot fit the outlines at any depth under the stated assumptions. On 15,233,304 more, a point exists only outside the measured interval. The remaining 101,075,806 admit at least one point in that interval. None of the interval searches stopped undecided. A separate compatible position for every ray would still not prove that one opaque surface could realise them all.

This table checks the **actual checked ten-view GLB**. Outline and range are the two disjoint failure fractions above. Possible is their complement. Depth counts ordinary first hits within the fixed tolerance. Joint counts the same hits that also project into every other enlarged silhouette. The last column counts depth hits lost under this extra test, including cases with a different possible depth. All percentages use the entire valid camera. Missing geometry fails both tests. These diagnostics leave the original scoring rules unchanged.

| Person | Sheet | View | Valid | Outline % | Range % | Possible % | Depth % | Joint % | Lost |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Orla | saved | Front | 2,978,448 | 1.08 | 5.15 | 93.77 | 73.30 | 71.87 | 42,658 |
| Orla | saved | Left | 3,435,471 | 0.87 | 15.68 | 83.45 | 52.74 | 51.70 | 35,630 |
| Orla | saved | Back | 2,912,735 | 0.95 | 8.24 | 90.82 | 61.53 | 58.08 | 100,665 |
| Orla | saved | Right | 3,462,035 | 0.46 | 9.87 | 89.67 | 61.54 | 58.86 | 92,651 |
| Orla | direct | Front | 3,013,137 | 1.22 | 7.90 | 90.88 | 69.34 | 55.70 | 411,225 |
| Orla | direct | Left | 3,527,864 | 1.13 | 21.60 | 77.26 | 48.62 | 46.04 | 91,119 |
| Orla | direct | Back | 3,008,100 | 0.98 | 12.81 | 86.21 | 56.17 | 47.50 | 260,881 |
| Orla | direct | Right | 3,560,736 | 0.56 | 16.62 | 82.82 | 55.30 | 50.98 | 153,882 |
| Arun | saved | Front | 2,593,197 | 14.92 | 1.35 | 83.74 | 52.63 | 50.10 | 65,510 |
| Arun | saved | Left | 2,833,986 | 3.90 | 31.77 | 64.33 | 35.14 | 34.86 | 8,054 |
| Arun | saved | Back | 2,215,658 | 0.03 | 2.83 | 97.14 | 74.40 | 72.11 | 50,767 |
| Arun | saved | Right | 2,887,179 | 3.45 | 24.89 | 71.66 | 40.70 | 39.89 | 23,426 |
| Arun | direct | Front | 2,884,798 | 13.60 | 8.30 | 78.10 | 57.51 | 51.73 | 166,831 |
| Arun | direct | Left | 3,213,035 | 4.58 | 26.64 | 68.78 | 45.34 | 42.63 | 87,282 |
| Arun | direct | Back | 2,504,265 | 0.07 | 12.81 | 87.13 | 78.95 | 69.52 | 236,106 |
| Arun | direct | Right | 3,154,349 | 3.57 | 18.73 | 77.70 | 53.09 | 50.59 | 78,888 |

On Orla’s replacement front, 411,225 points meet their own depth but project outside at least one other witness. On Arun’s saved left only 8,054 depth hits fail the additional test. However just 64.3% of the recorded intervals there have a possible position and the checked mesh realises about 35% jointly. This separates camera disagreement from error remaining on individually feasible observations.

In this diagnostic, the four-view and depth-disabled fits are evaluated against the same ten directions. The original four-camera test stays independent in the main study. See the [camera counts](cells.csv), [input regions](cells-regions.csv), [116 GLB comparisons](joint.csv) and [exported regions](joint-regions.csv). In the input ledgers, sampling, free and bounded have separate hit, rejection, omission and unresolved counts. In the export ledgers, sum the disjoint strata of a given camera or region to obtain its original denominator. Do not sum overlapping anatomical windows.

## How a depth is admitted or ruled out

The [implementation](../../pipeline/depth/intervals.py) uses the rigid transformation between camera frames. Each destination pixel coordinate is affine in the source depth. Use the whole line for the free test. Clip to the measured range ±2.896 mm for the bounded test. Each witness admits original foreground cells plus a 1 + √2 pixel rim allowance and another 2.896 mm of room. Include half a cell diagonal when deciding which cells this touches. A separate sampling-only test omits the physical room. These are explicit diagnostic allowances. They do not erode the source support or change the depth scores.

For each interval, [project its midpoint](../../pipeline/depth/intervals.cpp). If it lands in occupied cells in every camera, retain that single 3D point. Otherwise enclose the projected segment by a rectangle in each witness. An empty rectangle rules out the interval. Split any remaining interval in half. Limits of 32 levels and 4,096 visits protect against degenerate cell ties. Exceeding a limit is undecided. A witness valid for more restrictive masks also supplies a constructive answer for the corresponding relaxed test. The [study code](cells.py) reloads the stored witness depths and checks each by direct world-space projection.

These tests assume complete silhouettes. Treat the neck with particular care. [Opening the convex bound downwards](outline-test.md) removes almost all convex contradictions on Arun. The unfilled-cell calculation instead retains the actual bottom edge and shows the cost of the different cuts.

## A two-pixel failure on known geometry

With known distances constrained to zero error, two of 1,282,840 head rays failed the [first check](control/cells-centres.json). Both are in the front obliques near the lower cut. The left sample (391, 509) lies on triangle 121833. It projects to (391.622, 509) in the front. The triangle crosses this cell but misses its centre. The nearest occupied centre is 2.806 pixels away.

![Same synthetic triangle in two detector grids](control/subpixel.jpg)

On a known mesh it is possible to [enumerate edge crossings](subpixel.py) as well as covered pixel centres. This tests coverage of the entire detector cell. Using that independent construction for the synthetic witness silhouettes recovers every original centre on the solid, head and full body, 2,794,772 rays, with no change to source depths or numerical tolerances. The extra triangles are unavailable on real images. Thin edges remain a limitation of any test on raster masks. The two [minimal cases](control/subpixel.json) and [original programme](revisions/cells_centres.py) are preserved.

## Reuse

The optional [command](reproduction.md#a-new-portrait) runs before sculpting. Its separate [implementation](../../pipeline/turnaround/ray_check.py) recomputes the free and bounded tests independently. Four witnesses use only the main silhouettes. Every native label and anatomical count was compared to the archived study results on the Orla replacement with four and ten witnesses and on Arun with an additional close portrait. The PNG identifies the five classes. In the numerical archive, −2 is outside the tested domain, −1 is undecided, 0 is impossible and 1 is a stored point. The possible depths are examples, never inputs to an ordinary fit.

[First control](checks/cells-centres.txt) · [Cell coverage](checks/cells-control.txt) · [Unit tests](checks/interval-tests.txt) · [All rays](checks/cells.txt) · [Export checks](checks/cells-export.txt) · [Ten-view command](checks/raytest-verified.txt) · [Four-view and close commands](checks/raytest-other.txt) · [Check summary](checks/cells-report.txt)
