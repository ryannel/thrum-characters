# Why does the same edit move one side more?

[Signed section test](section-response.md) · [Study](README.md) · [All coefficients](sensitivity.csv) · [Orla](orla/section-response/sensitivity.json) · [Arun](arun/section-response/sensitivity.json) · [Log](checks/sensitivity.txt)

The two bumps are symmetric. On Arun the ten-view export recovers 44.1% of the commanded change on the negative X side and 19.7% on positive X. Part of the difference is already present after the first three frontal iterations. At that point neither profiles nor obliques have entered the range solve. On Orla the larger difference emerges later.

The coordinate signs refer to the displayed frontal camera. Each half omits the centre column. The combined coefficient includes all 209 columns. All three are projections of the signed depth change onto the intended change. The following measurements come from the original two end-to-end runs for each person.

| Person | Stage | −X | +X | Whole |
| --- | --- | ---: | ---: | ---: |
| Orla | First pass | 0.1864 | 0.1764 | 0.1814 |
| Orla | Joint | 0.2481 | 0.3174 | 0.2828 |
| Orla | Fine | 0.3610 | 0.4966 | 0.4288 |
| Orla | GLB | 0.3610 | 0.4966 | 0.4288 |
| Arun | First pass | 0.1896 | 0.1085 | 0.1490 |
| Arun | Joint | 0.2979 | 0.1400 | 0.2189 |
| Arun | Fine | 0.4410 | 0.1965 | 0.3187 |
| Arun | GLB | 0.4410 | 0.1965 | 0.3187 |

## How much changes when the weights stay fixed?

Replay only the [initial registration](../../pipeline/clay/depth_fit.py). Store the per-pixel Cauchy weights at each iteration on the unmodified inputs. Use that sequence on both the raised and recessed fields. Without a depth edit this reproduces every measured column at every step exactly. Under the edit, Arun’s positive side now recovers 19.7% at the end of registration, up from 10.9%. The difference between sides falls from 8.1 to 3.0 percentage points. The weight change therefore accounts for part of the uneven response. The two sides of the actual face, including their starting geometry and measured slopes, need not be symmetric.

Proposal is the first computed movement before multiplying by 0.87 and limiting strain. The next columns follow the actual applied updates. The last two columns split the third update by side. For the linear projection they split just the proposal.

| Person | Change | Proposal | After 1 | After 2 | After 3 | −X | +X |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Orla | Original weights | 0.1824 | 0.1587 | 0.1819 | 0.1814 | 0.1864 | 0.1764 |
| Orla | Freeze weights | 0.2405 | 0.2092 | 0.2262 | 0.2215 | 0.2322 | 0.2109 |
| Orla | Pseudo-Huber | 0.2239 | 0.1948 | 0.2086 | 0.2057 | 0.2160 | 0.1955 |
| Orla | Omit normal term | 0.2061 | 0.1793 | 0.2031 | 0.2017 | 0.2080 | 0.1954 |
| Orla | Omit bending | 0.2225 | 0.1409 | 0.2151 | 0.2267 | 0.2319 | 0.2214 |
| Orla | Omit both terms | 0.2616 | 0.1836 | 0.2497 | 0.2595 | 0.2682 | 0.2507 |
| Orla | Quadratic | 0.2719 | 0.1960 | 0.2329 | 0.2322 | 0.2476 | 0.2168 |
| Orla | Linear projection | 0.9858 | — | — | — | 0.9880 | 0.9836 |
| Arun | Original weights | 0.1548 | 0.1347 | 0.1500 | 0.1490 | 0.1896 | 0.1085 |
| Arun | Freeze weights | 0.2399 | 0.2088 | 0.2178 | 0.2121 | 0.2271 | 0.1971 |
| Arun | Pseudo-Huber | 0.2059 | 0.1769 | 0.1916 | 0.1881 | 0.2082 | 0.1680 |
| Arun | Omit normal term | 0.1733 | 0.1508 | 0.1678 | 0.1666 | 0.2094 | 0.1238 |
| Arun | Omit bending | 0.1896 | 0.1649 | 0.1870 | 0.1874 | 0.2385 | 0.1363 |
| Arun | Omit both terms | 0.2220 | 0.1932 | 0.2172 | 0.2170 | 0.2710 | 0.1630 |
| Arun | Quadratic | 0.2797 | 0.2021 | 0.2388 | 0.2328 | 0.2248 | 0.2407 |
| Arun | Linear projection | 0.9933 | — | — | — | 0.9820 | 1.0046 |

* Pseudo-Huber uses the square root of the original residual weight. Quadratic gives all residuals the same weight before geometry and measurement confidence.
* Omission tests remove the tangent-normal penalty, the thin-plate penalty or both. The other constraints on spatial variation and total displacement remain. Their effects interact.
* Linear projection replaces the frontal residuals with the known displacement alone on the same visible first hits and subdivision basis. It keeps the numerical diagonal and image weights. It omits surface priors, normal penalties, robust weighting and step limits. This is a local capacity test. It gives no guarantee of a viable full mesh.

## Where the weighting changes

These are medians on the original packed grids within 1.5 mm horizontally and 1 mm vertically of each centre. Both centres are on the original 19 mm section. The signed residual e is requested depth minus initial rendered depth. The unsigned change d comes from the positive bump. Both are in model mm. The weighting function is w(e) = 1 / (1 + (e / 4.375)²). The secant is the change in e × w(e) between e − d and e + d divided by 2d. The last column counts nonpositive secants.

| Person | Field | X | Rays | e | d | Weight | Secant | ≤ 0 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Orla | Portrait | − | 24 | 3.99 | 2.76 | 0.546 | 0.154 | 0 |
| Orla | Sheet | − | 35 | 0.06 | 2.75 | 0.994 | 0.707 | 0 |
| Orla | Portrait | + | 24 | -1.28 | 2.74 | 0.921 | 0.628 | 0 |
| Orla | Sheet | + | 40 | -2.52 | 2.73 | 0.751 | 0.433 | 0 |
| Arun | Portrait | − | 12 | -1.76 | 2.78 | 0.861 | 0.566 | 0 |
| Arun | Sheet | − | 24 | 1.20 | 2.76 | 0.930 | 0.640 | 0 |
| Arun | Portrait | + | 15 | -3.63 | 2.77 | 0.593 | 0.221 | 3 |
| Arun | Sheet | + | 24 | 3.50 | 2.77 | 0.609 | 0.246 | 0 |

On Arun’s positive side the two fields ask for changes in opposite directions at the start. The typical weighted response in each is less than a quarter of the imposed differential. The secant describes one term in the right-hand side. It cannot predict the final displacement alone. The matrix weights also change, a blurred residual contributes to the target, and neighbouring controls share the motion.

These runs explain attenuation in a specific inconsistent test. Giving every conflicting ray more influence can also propagate wrong depth. The alternate updates stop before the joint fit and do not replace any exported candidate.
