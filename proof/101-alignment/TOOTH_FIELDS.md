# Which sensor sees the gap?

24 December 2026. **Both normal estimates place 41 of 44 measured seams near the image boundary. Both depth estimates do so at 7.** [Front smile](http://127.0.0.1:5301/?study=crownfields1&case=smile%2Ffront) · [profile smile](http://127.0.0.1:5301/?study=crownfields1&case=smile%2Fleft) · [low bite](http://127.0.0.1:5301/?study=crownfields1&case=bite%2Flow). No master or calibration changed. The previous dental solver used projected contours and contact constraints. The bad high-frequency depth signal did not directly drive the individual tooth fit.

## What was measured

Use the identical fixed image masks as the [camera audit](DIAGNOSIS.md). Each one of 44 candidate seams has two observed upper neighbours. The first three gaps on each side and the centre are eligible in each available view. A horizontal strip requires visible material 2.4 mm on each side and at least 1.28 mm of continuous vertical support. If either estimate has holes at too many stations, abstain.

Along each line compute the signed horizontal normal turn across ±0.8 mm. Independently measure recession of the middle sample relative to the chord between those two depth samples. Repeat at 0.16 mm steps over ±1.6 mm and pool each position over the supported rows by median. For a positive location test the peak must be within 0.64 mm of the segment seam, with positive response at the seam beating both ±1.6 mm controls. Require this on the original and the mirrored inference. All units use the nominal photographic scale. The displayed high-pass depth is solely for visibility. The measurement uses the unfiltered registered map.

| Development measurement | Candidate seams | Normal turn localized | Depth localized | Insufficient |
| --- | ---: | ---: | ---: | ---: |
| Five smile photos | 24 | 22 | 5 | 1 |
| Four bite photos | 20 | 19 | 2 | 0 |
| Same photos, move strips by ±1.28 mm | 88 | 1 | 1 | 2 |
| Reopened prior, own visible seams | 44 | 35 | 35 | 9 |
| Reopened dental sculpt, own visible seams | 44 | 36 | 36 | 8 |

The displaced strips are a negative control. The rigid mesh uses exact visible triangle IDs with the same strip rule, so it tests the instrument under a known scene. It is not a pairwise photo match. The mesh checks use a single exact render per view. The photo estimates come from the same pixels as segmentation. Their agreement cannot prove camera calibration, a label, physical depth or a shared 3D seam. A partially occluded tooth does not necessarily produce a visible groove. Do not treat a weak score as an absent tooth.

Across all supported photographic strips the median turn was 31.07° and the median recession was 0.0137 nominal mm. The median signed horizontal difference between the normal peaks in the two passes was 0.32 mm. This is a material fraction of the allowed tolerance. The corresponding render signals on the independent visible set were 47.92° and 0.780 mm. These are local contrasts, not target anatomy.

## Trace the striping upstream

The raw 768 × 1024 point maps already carry a diagonal pattern. Measure a four-cell period on complete detector cells before warping the field into the crop. Use mixed differences to suppress smooth trends, then estimate both complex coefficients in each balanced 4 × 4 block. An early median grouped only by the four phases aliased the opposite diagonal under unbalanced support. A synthetic reversal test caught it. The final test estimates both directions with full cells.

In the nine mouth regions the median amplitudes of the two diagonals were 0.123 and 0.0036 nominal mm. After mirroring the input and reversing the map into the same image coordinates the amplitudes became 0.0024 and 0.0925. The dominant orientation reversed on all nine. This localizes an error before Blender, image registration or mesh projection. It does not isolate a particular model layer or show how much of the missing groove is caused by that error. [Earlier body work](../83-body/PHOTO-FRONT.md) used translated exposures to measure this component. Two mirror readings alone do not supply that experiment. No bias correction was applied.

## Repeat

Use the [study environment](README.md) with `sourcegeo1` and its immutable inputs from [the geometry check](GEOMETRY.md). Use fresh names. A first local pilot produced the same photo results in 17.97 seconds.

```sh
$p $s/source_fields.py fieldcheck2
$p $s/source_fields.py fieldcheck3 --master rimclean1
$p $s/source_fields.py fieldcheck4 --level 2
$p $s/history.py publish crownfields1 fieldcheck2 --before fieldcheck3
$p $s/desk_check.py fieldsdesk1 --study crownfields1 --sample smile/front
$p -m unittest tests/test_field_support.py tests/test_evidence_gate.py tests/test_view_conflict.py tests/test_inspection.py tests/test_side_lens.py
```

Times were 17.81, 17.88 and 21.40 seconds. Every recorded photo profile and raw phase measurement agreed across all three runs. Increasing subdivision maintained the 36 supported mesh sites. All 28 focused tests passed. Original and reflected observations, the two Blender files, the custom controls and all plots stayed local. No acquisition, charge, or new blind subject.
