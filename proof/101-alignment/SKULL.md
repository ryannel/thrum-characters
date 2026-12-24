# Is the source asking a rigid part to move?

24 December 2026. A question raised by the Nessa smile. No change to a mesh or to a reference. This tests repeat exposures at the **same view**. It cannot certify calibration between different angles of one expression.

## Reproduce

Use the [offline environment](README.md) with the local training exposures and select a fresh tag.

```sh
$p $s/fixed_skull.py skullcheck4
$p -m unittest tests/test_frame_evidence.py
```

Open `.cache/review101/skullcheck4/registered.jpg` and `pairs.json` together. Green marks extend the first edge across each row. Amber samples the new edge. A rejected view, poor support and a weak edge are different outcomes. All RGB, descriptors, landmarks, mattes and transformations stay private. The study uses only verified, existing acquisitions. No provider calls, GPU time or incremental spend.

## Independence and limitations

1. Keep the approved smile pixels fixed for each bearing. Load the exact neutral and expression receipts. Only use the training split, including its rejection log. The landmark on the smile chooses the centre of one crop. Grid scale comes from the fixed capture metadata. No fitted tooth location, semantic mouth mask, expression key, depth estimate or predicted lip shape supplies an edge.
2. Build root-normalized SIFT descriptors at native resolution. Retain mutual ratio matches in the interior of the upper head using the neutral foreground. Exclude the mouth, neck, shoulders and backdrop. Collapse near-duplicate locations. Hold out every fourth position in spatial order before estimating a single similarity with RANSAC and a least-squares refinement. Require spatial support and held matches. Report the median of **all** held errors and the median of their inliers separately. Never let a feature close to the mouth choose the registration. Moving upper skin, viewpoint changes and repeated generative texture can still bias this test.
3. At each of two fixed lateral bands, record the strongest sustained downward brightness drop. Require separated competing peaks and local agreement across columns. Compare identical columns across the registered photographs. Repeat with translation alone, no alignment, the older transforms and narrower and wider bands. Inspect the originals to decide whether those drops represent the free edge of the same tooth. A highlight, tongue, skin fold or partly covered tooth can produce a strong edge.
4. Trigger `drift` only when both columns and the translation and width checks exceed the larger of 2 px, nominal 0.6 mm and twice the largest vertical change produced by fitting separate halves of the registration sites. `within` only describes those bands at that inspection tolerance. An ambiguous result stays `weak`. None of these are confidence intervals or anatomical standards. Freezing a weak result into a shape target would hide the uncertainty.

## What happened before the sculpt

The requested high-angle smile was already rejected. Matching its upper head to the corresponding high neutral returned only 11 distinct candidates. Comparing it to the frontal smile instead supported 351 fit and 121 held matches, median 0.59 px across all 123 held positions. This input provides a duplicate bearing. It cannot explain the earlier profile fit because it never entered that fit.

The five admitted neutral and smile pairs support an upper-head registration. The neutral-to-smile check on the left has 64 fit and 16 of 24 held matches. The old and new transforms differ by about 0.6 and 0.3 pixels at the mouth on that side. The front differs by 5.9 and −4.3 pixels. The low neutral has only 12 fit and 4 of 7 held matches. Inspect that weaker registration separately from the much stronger low smile-to-vowel pairs.

| Relative to the smile, in native pixels | Front | From below | Three-quarter |
| --- | ---: | ---: | --- |
| EE | −11.2 | −25.0 | weak |
| AA | −9.1 | −26.5 | weak |
| Bite | −1.1 | −6.7 | weak |
| Lip contact | −0.1 | weak | weak |

Negative means the apparent lower edge of the **upper** incisors moved up. The low EE comparison has 62 fit and 24 of 24 held matches with a median of 0.36 pixels on held locations. The low AA comparison has 65 fit and 23 of 25 held matches, median 0.47 pixels. Splitting the upper-head support changes the extrapolated vertical alignment by at most 0.28 and 0.45 pixels respectively. The apparent drift remains at 25–27 pixels through all the alignment and width comparisons. The edge remains exposed against the dark cavity on both vowels. Ordinary head registration noise does not explain that shift. The front EE comparison has only 6 of 15 held matches, so its exact magnitude is less reliable. An earlier pilot using all inliers gave a front AA shift of 10.5 pixels before the held check and the background exclusion. The low result replicated.

This challenges the assumption that one set of rigid upper incisors can reproduce **all expression images at their locked views**. It gives no licence to animate upper teeth to absorb the discrepancy. Nor does it decide which photograph has the desired placement. Changing a jaw control can change visibility. It cannot translate a rigid upper incisor between two fully exposed positions. Before comparing across angles, check the turning camera, tooth identities, and competing causes independently.

`skullcheck2` took 16.24 seconds on a cold derived cache. `skullcheck3` took 8.22 seconds. The montages matched byte-for-byte, and the reports matched with elapsed time removed. Tests cover known pure camera movement, outliers, a moving local patch, a narrow baseline, duplicated evidence, a blank exposure, conflicting edges and a known 23-pixel shift. This is diagnostic work on development captures. No blind identity or reserved camera was opened.
