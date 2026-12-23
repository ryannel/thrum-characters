# Which ridges follow colour?

23 December 2026 · [Current maps and their limits](PHOTO-FRONT.md) · [Check disagreements](http://127.0.0.1:5204/references/?fields=3575c3b8f9025fef220c37d7fb327f3711b697f887001ca3314d2a6b26222690&region=Torso&l=normal&r=agreement) · [Direct vs inferred normals](http://127.0.0.1:5204/references/?person=orla&geometry=971eb3050456d5d6ad325804b449278a7d780967dbcc01c155b2132ab5d3b4b3&a=0903aadb9a5fa129730c5985f612e22076858fedbdbd7da962aa0a711f6b38ff&b=7482188a9c52a762070e268c2fbd623f59a5abc28dcc8bbe886a779ce96b8a47&region=Fit&l=normal&r=normal&native=1&x=0.00011809&X=0.00011809&y=-0.21362071&Y=-0.21362071&z=0.31&Z=0.31)

**Keep the direct normal and depth fields.** Both respond to the blue
boundaries. A cleaner-looking surface can also replace real shape. The
inference link compares two research images using the first outline. The
measurements confirm that every direct upper-edge sample on that link is
identical to the current normal map. These candidates have no effect on a
sculpt or on the viewer’s 16-bit front downloads.

## What changes with framing?

[The window test](h3_photo_context.py) looks for crops with room around
both upper marks. Four qualify. The unreflected waist framing has the fewest
sharp turns across 12-pixel chords. In the reserved torso view its median
direction difference rises from 1.37° to 1.68°. Its result on the right is
also worse at four pixels. A low-frequency [tilt fit](h3_photo_directions.py)
against the whole body improves that target from 1.91° to 1.12° on unused
blocks, yet makes four of the ten separate normal checks worse. Keep the
rotation-only calibration.

For [the scale test](photo-edges.json), use the same complete, supported
radial lines at all three spacings, independently of any measured values.
For eight points half a spacing either side of the crossing and extending
out at constant steps, compare the largest of the three turns around the
crossing with the larger of the two outermost turns. Count excesses above
5°. A true crease or silhouette nearby can also produce a large reading.

| Reading | Upper left, 868 lines | Upper right, 861 lines |
| --- | ---: | ---: |
| Spacing in native pixels | 4 / 12 / 24 | 4 / 12 / 24 |
| Direct normals | 280 / 120 / 36 | 211 / 0 / 0 |
| Selected waist window | 265 / 0 / 0 | 458 / 0 / 0 |
| Narrow estimate | 0 / 0 / 0 | 0 / 0 / 134 |
| Broad estimate | 0 / 0 / 0 | 0 / 0 / 0 |
| Directions from depth | 230 / 456 / 112 | 8 / 92 / 39 |

The lower marking has 1,562 complete lines. The direct normals have
0 / 116 / 627 excesses there and depth slopes have 3 / 133 / 510. The
boundary doubles back on some rays. It cuts across real changes of shape,
so this experiment leaves the entire lower area alone.

## Independent tests of each correction

[Paired normal controls](photo-controls.json) come from earlier returns
with an extra disk on a clear region and the corresponding unmarked
prediction. Keep original lights and camera. Each test includes a second
pass over the clear region alone to detect false positives. These are
diagnostics of a model response, with some shared exposures and tuning on
the same examples. They do not measure error against a scan.

[The two normal estimates](../../pipeline/depth/photo_fields/rims.py)
measure the repeatable change along the two upper edges. A quadratic through
observed flanks predicts a local trend. Low angular harmonics estimate the
residual, and a separate radial tilt can reach beyond the narrow band.
Both reduce median error at the six hard test marks, leave the three soft
tests unchanged and make zero changes on unmarked inputs. In the matched
Orla control the median at the added disk goes from 3.66° to 2.72° with the
narrow estimate and 2.94° with the broad one. At the two real upper edges
the tilt reaches the **opposite** signed limit. The narrow estimate creates
the 24-pixel bend above. The broad estimate changes 568,865 directions by
up to 10.60° and raises the withheld torso median to 1.48°. Its visual
advantage cannot establish the true surface.

[Height controls](photo-height-control.json) test depth without feeding in
normals. [Fit](h3_photo_height_control.py) a cubic to the two outer flanks
of each radial trace. Compare the median departures in twelve sectors.
Require a repeatable peak close to the colour transition with full sensor
support. Apply the trial response to the paired controls only. Use one
scale and offset fitted beyond 1.55 radii before comparing heights and
their spatial derivatives inside the test band. Scores are median height
error, median slope error and 95th percentile slope error in the original
prediction units and units per detector cell.

- The wide test detects six of nine added marks. Median height error falls
  in five and increases 10.5% for the quarter fade. Median derivative error
  improves in three and worsens in three. The wide flanks are complete on
  just 529 of 720 rays per upper edge, requiring every interpolation neighbour.
- The compact test has full support, yet detects zero of the nine added
  marks. Both tests leave all nine unmarked controls alone.

These results justify showing the disagreement to a reviewer. Another
independent angle would help decide the shape at the marked edges.

## Repeat offline

Restore the [photo checkpoints](PHOTO-FRONT.md) and saved control bundles
used by [the earlier study](h3_edge_response.py). Run from the project root.

```sh
export THRUM_OFFLINE=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m unittest tests/test_body_photo_edges.py
.venv/bin/python proof/83-body/h3_photo_edges.py --rebuild --check
.venv/bin/python proof/83-body/h3_photo_height_control.py --check
```

Omit `--rebuild` to recheck the existing alternatives. Each experiment
has separate data, change counts and an input digest. No image request
or GPU rental is needed.
