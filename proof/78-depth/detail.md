# Detail at the same surface sites

[Study](README.md) · [All pairs](detail.csv) · [Orla](orla/capture.md) · [Arun](arun/capture.md) · [Measurements](checks/pigment-detail.txt)

The approved sheets have fine contrast in individual cells. Very little of it lines up at fixed surface sites in adjacent views. On the new Orla sheet the median correlation across the ring falls from 0.574 for broad brightness to 0.092 at the middle scale and 0.010 at the finest. On Arun’s approved unlit sheet it falls from 0.697 to 0.070 and 0.022. The observations cannot establish that individual freckles, pores or other fine marks persist around the head.

![Approved sheets in order with adjacent correlations](detail.jpg)

## How to read the comparison

Use the [original colour-only poses](coverage.py) and the study 75 mesh for every attempt by the same person. Use the original pupil line and span for the portrait camera. For each triangle sample three points and give each one third of the triangle area. Require first-hit visibility and an incidence cosine of at least 0.5 in both cameras. Keep sites farther than 4.9 mm from the colour rim so even the sensitivity check has three broad Gaussian radii of context. The CSV includes mutually visible area, the part meeting incidence, and the final measured area. The registration receives no local adjustment.

At native resolution convert sRGB to linear luminance. Blur at σ = 0.15, 0.4 and 1.5 model mm. Broad is the log of the last signal. Mid and fine subtract neighbouring log signals. Measure area-weighted Pearson correlation. The first three coefficients compare the portrait with the sheet front. The last three are the medians of eight adjacent comparisons around the head. Minimum area in mm² is the smallest of the eight common measured areas. Very small areas and low contrast make correlations unstable. Dashes indicate no usable comparison.

| Person | Sheet | Region | Min area | Portrait broad | Mid | Fine | Ring broad | Mid | Fine |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Orla](orla/detail.json) | Early | head | 16977 | 0.578 | 0.732 | 0.165 | 0.707 | 0.072 | 0.004 |
| [Orla](orla/detail.json) | Early | crown | 2021 | 0.729 | 0.022 | -0.115 | 0.739 | 0.034 | -0.021 |
| [Orla](orla/detail.json) | Unlit | head | 16541 | 0.608 | 0.825 | 0.282 | 0.691 | 0.053 | 0.016 |
| [Orla](orla/detail.json) | Unlit | crown | 1915 | 0.703 | 0.554 | 0.095 | 0.585 | -0.000 | 0.006 |
| [Orla](orla/detail.json) | Orbit | head | 17406 | 0.645 | 0.763 | 0.184 | 0.574 | 0.092 | 0.010 |
| [Orla](orla/detail.json) | Orbit | crown | 1950 | 0.639 | 0.465 | 0.083 | 0.350 | -0.003 | 0.019 |
| [Arun](arun/detail.json) | Unlit, metered | head | 19027 | 0.967 | 0.756 | 0.192 | 0.697 | 0.070 | 0.022 |
| [Arun](arun/detail.json) | Unlit, metered | crown | 1384 | 0.722 | 0.535 | 0.015 | -0.322 | 0.015 | 0.022 |

The [per-pair records](detail.csv) also include the crown and underside against each ring camera. Every colour rejection is excluded before this measurement. In particular there is no colour comparison to Arun’s geometry-only sheet.

## Why the fine test is sensitive

Keep the first image and the set of sites fixed. Comparing the same pixels returns one. Sampling that image again just 0.4 mm away horizontally or vertically lowers the correlation even when nothing about the person or light has changed. These controls do not select a shift for the paired result. Here are the ring medians.

| Person | Sheet | Band | Same | Horizontal | Vertical | Actual pair |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [Orla](orla/detail.json) | Early | broad | 1.000 | 0.998 | 0.998 | 0.707 |
| [Orla](orla/detail.json) | Early | mid | 1.000 | 0.935 | 0.904 | 0.072 |
| [Orla](orla/detail.json) | Early | fine | 1.000 | 0.355 | 0.321 | 0.004 |
| [Orla](orla/detail.json) | Unlit | broad | 1.000 | 0.999 | 0.997 | 0.691 |
| [Orla](orla/detail.json) | Unlit | mid | 1.000 | 0.916 | 0.900 | 0.053 |
| [Orla](orla/detail.json) | Unlit | fine | 1.000 | 0.307 | 0.296 | 0.016 |
| [Orla](orla/detail.json) | Orbit | broad | 1.000 | 0.998 | 0.997 | 0.574 |
| [Orla](orla/detail.json) | Orbit | mid | 1.000 | 0.925 | 0.915 | 0.092 |
| [Orla](orla/detail.json) | Orbit | fine | 1.000 | 0.350 | 0.328 | 0.010 |
| [Arun](arun/detail.json) | Unlit, metered | broad | 1.000 | 0.999 | 0.999 | 0.697 |
| [Arun](arun/detail.json) | Unlit, metered | mid | 1.000 | 0.857 | 0.913 | 0.070 |
| [Arun](arun/detail.json) | Unlit, metered | fine | 1.000 | 0.139 | 0.435 | 0.022 |

The high-frequency result measures the combination of capture, pose, surface error and resampling. The upper face, eyelids, ears, lips and beard all affect the whole-head measurements. The crown is separately reported to show what happens away from high-contrast facial landmarks. These are appearance checks. They do not identify a person or establish a cause for any individual mismatch.
