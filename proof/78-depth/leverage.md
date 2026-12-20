# Which observations move the measured surface?

[Study](README.md) · [Plan](crossings-protocol.md) · [Step record](orla/saved-leverage.json) · [Every term](leverage.csv) · [Sums](leverage-sums.csv) · [Detector test](crossings.md)

The first frontal update increases the height of Orla’s bridge by 4.48 mm over the chord. The two depth fields supply most of the movement. At the visible temple ridge, pressure from the front outline and the right depth field combine to create relief that neither field directly measures. Removing false internal occlusion steps changes the final ridge height by about a thousandth of a millimetre.

![What the measurements say at the temple](orla/ridge.jpg)

## Reading the five rays

Keep the same native samples throughout. At the bridge, project x = −21, −10.5, 0, 10.5, 21 mm and y = −19 mm into each frontal camera. Use the nearest pixel without the row average or smoothing of the width ruler. At the temple use columns 1052, 1081, 1110, 1139, 1168 on row 906 of the right camera. That location was identified after viewing the clay. The probes only read the results.

Height is the middle sample minus the mean of the ends. Positive is toward the camera. The two intermediate values in the CSV measure the flanks relative to half relief. The source heights in model mm are portrait section 25.667, sheet section 24.204, temple -0.141. This diagnostic measures height separately from width.

## Height change in model mm

Within each stage, sum the seven change columns and the initial height to get the final height, up to rounding. The small differences between the end of the cage fit and the start of the fine fit include contact handling, margin relaxation and the second subdivision. Jump is the interior visibility term. Projection is the difference between the linear proposal and the actual new first hits before limiting strain.

| Probe | Stage | Before | Depth | Normals | Prior | Outline | Jump | Projection | Strain | After |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Portrait section | Registration | 19.179 | 5.5087 | 0.5910 | -1.6212 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 23.657 |
| Portrait section | Cage | 23.657 | 0.8687 | 0.2455 | -0.0721 | -0.5885 | -0.0004 | -0.0025 | 0.0000 | 24.108 |
| Portrait section | Fine | 24.058 | -0.0917 | 0.0166 | 0.0508 | -0.3284 | 0.0001 | 0.0090 | 0.0000 | 23.714 |
| Sheet section | Registration | 19.187 | 5.4755 | 0.6000 | -1.6156 | 0.0000 | 0.0000 | -0.0000 | 0.0000 | 23.647 |
| Sheet section | Cage | 23.647 | 0.8688 | 0.2644 | -0.0765 | -0.5873 | -0.0004 | -0.0129 | 0.0000 | 24.103 |
| Sheet section | Fine | 24.057 | -0.1015 | 0.0179 | 0.0496 | -0.3267 | 0.0000 | 0.0115 | 0.0000 | 23.708 |
| Temple | Registration | 0.218 | -0.0045 | 0.0024 | 0.0013 | 0.0000 | 0.0000 | -0.0001 | 0.0000 | 0.217 |
| Temple | Cage | 0.217 | 1.6996 | -0.4270 | -0.6840 | 0.6138 | -0.0018 | -0.0027 | 0.0000 | 1.415 |
| Temple | Fine | 1.368 | 1.0947 | -0.0731 | -0.3926 | 0.3568 | 0.0030 | 0.0329 | 0.0000 | 2.389 |


The height at the portrait section reaches 23.714 mm after the fine solve. The left and right profile outlines together oppose further forward projection by 0.917 mm over the cage and fine updates. The original width test still reads 20.2 mm. These two observations can both be true because the chord endpoints can also move.

At the temple, the right range alone contributes −2.59 mm to the centre’s position across the cage and fine steps. It pulls the endpoints inward even more. Its resulting contribution to height is +2.92 mm. The sheet-front silhouette contributes +2.51 mm at the centre, or +1.12 mm to height. The prior and normals oppose the ridge. After the second subdivision the first fine step alone raises the height from 1.37 to 2.26 mm. Both the raw and checked exports measure 2.389 mm. The angular and range observations on the isolated chord put it between −0.14 and +0.16 mm.

## What counts as a contribution

The [instrumented replay](leverage.py) uses the frozen trajectory. For the actual normal equations A x = b and the five projected depth derivatives J, solve Aᵀ Y = Jᵀ. The contribution of one right-hand side bᵢ is 0.87 Yᵀ bᵢ. The constant is the original step fraction. Sum contributions before strain limiting to recover the linear proposal. The largest numerical discrepancy is 1.33e-15 mm. The inverse includes all other observations, bending, damping and strain energy. The prior column is only the force from displacing the starting surface. Removing an observation from the solve changes its stiffness, visibility and future weights. These conditional contributions cannot predict that intervention on their own.

An [initial independent check](checks/crossings-rows-first.txt) detected that the first diagnostic labelled several outline rows as depth jumps. The corrected replay reads the active contour log by name. A [second implementation](crossing_terms.py) accumulates each jump block individually. The two now agree per camera and per sample. Both reproduce the frozen GLB byte for byte.

[Actual solve](checks/leverage-orla.txt) · [Separate jump check](checks/crossings-orla.txt) · [One-step interventions](orla/saved-crossings.json)
