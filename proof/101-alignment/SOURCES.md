# Disputed observations and profile motion

24 December 2026. Inspect [the side vowel](http://127.0.0.1:5301/?study=seecheck4&case=aa%2Fleft&plate=detail&metric=source_conflict) or [a smiling profile](http://127.0.0.1:5301/?study=seecheck4&case=smile%2Fleft&plate=detail&metric=excursion). The first issue affects interpretation of the tooth score. The second also affects any proposed fix.

## A missed tooth

On the registered left AA, the archived label reader gives **0.10 mm²** of likely enamel. The source clearly shows exposed lower teeth. A supplementary local sensor sees **26.65 mm²**, including **25.22 mm²** farther than 0.65 mm from any likely enamel. It uses the possible oral opening, locally low redness, warm chromaticity and proximity to red shade in the same daylight photo. It never uses the mesh or predicted enamel to find that patch. Only after finding patches does it check their distance to likely enamel.

The two methods disagree at **one of 27 usable views**, across six development actions on one subject. The remaining two views in the manifest are rejected registrations. All usable crops were inspected. Both readers can miss an entire opening. Colour depends on light, complexion, tooth colour, compression, glare and white balance. The heuristic underestimates much of the enamel. Neither a positive nor a negative reading is an independent tooth segmentation. No claim about recall or precision on new subjects. This first check does not detect a swap of upper with lower.

A disagreement over both 4 mm² and 23% of detected area flags `enamel/source_conflict`. The enamel and per-arch scores, including hidden rays, lose eligibility for a positive comparison. Keep the original estimate, disagreement map and geometric rendering. No replacement pixels or fit data are invented. The dark cavity and central tongue remain uncertain on this particular profile. A failed source check can be stable across both versions of a model. Review absolute alerts alongside changes.

## Which part of the error was already there?

Use the stored rest and action registrations and identical fixed cameras for the two evaluated mesh states. The studio edge is the outermost foreground crossing along each horizontal line. Report the RMS mismatch in the neutral outline, the posed outline and the change between them. The viewer tooltip also gives the signed mean and absolute p95. Positive means the digital silhouette sticks out farther or moved farther forward. This is a projected outline including any teeth. It cannot identify a muscle or track a material point. Split into three 15 mm intervals from 13 mm above to 32 mm below the neutral lip seam. Require 82% joint coverage and a clean background. Flag RMS above the greater of 1.25 mm or twice the stored registration residual. The paired change threshold is 0.25 mm. All are development review settings.

On the `material1` neutral, the upper interval is forward by 5.29 mm on the left but only 2.91 mm on the right. The lower interval on left AA travels 1.85 mm too far back. On the first attempt at multi-view lip travel (`liptrace4`), smile profile visibility improves. The lower interval also loses ground. Left smile travel error goes from 2.89 to 4.41 mm RMS and right from 2.75 to 4.07 mm. Moving a single strip of mouth backward would be a poor fix. Check the opposing profiles, exposure and whole-face travel before changing model geometry or registration. See [hidden surfaces](MANDIBLE.md) and [the observation model](ORAL.md).

## Replay

Set [the study environment](README.md) with local observations `headoral2`. Choose unused labels. Both sides must use the same measurement code. The comparison gate exits 2 after writing its report if any row regresses. The labels used in the link above were `guide0` and `guide4`. The two runs took 18.50 and 17.58 seconds locally. No new model calls, data transfer, sampling or rental.

```sh
$p $s/mouth.py material1 oldguide
$p $s/mouth.py liptrace4 newguide
$p $s/history.py publish checkteeth newguide --before oldguide --gate
$p $s/history.py serve
# Another terminal with the same environment
$p $s/desk_check.py checksource --study checkteeth --sample aa/left
$p -m unittest tests/test_oral_checks.py tests/test_inspection_layers.py tests/test_inspection_visibility.py
```
