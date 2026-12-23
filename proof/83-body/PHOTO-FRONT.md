# Orla’s front maps

23 December 2026 · [Open both maps](http://127.0.0.1:5204/references/?fields=3575c3b8f9025fef220c37d7fb327f3711b697f887001ca3314d2a6b26222690) · [Check the fingers](http://127.0.0.1:5204/references/?fields=3575c3b8f9025fef220c37d7fb327f3711b697f887001ca3314d2a6b26222690&region=Other%20hand&l=colour&r=normal) · [Compare the face](http://127.0.0.1:5204/references/?fields=3575c3b8f9025fef220c37d7fb327f3711b697f887001ca3314d2a6b26222690&region=Face&l=normal&r=slope) · [Check the blue edges](http://127.0.0.1:5204/references/?fields=3575c3b8f9025fef220c37d7fb327f3711b697f887001ca3314d2a6b26222690&region=Torso&l=normal&r=agreement)

One covered 5,632 × 8,448 exposure supplies both maps. The independent
Sapiens2 5B estimators each see a full frame and crops of the same pixels.
The normals are directions in camera coordinates. Depth is relative height
toward the camera. The two maps share the photo, mask and coordinates.
Neither field is a constraint on the other. The 47.6 MP canvas includes
background. Local resampling cannot recover detail absent from the source.

## Inspect

Use **Reference library → Orla · Front maps**. The first selector above
each panel chooses processing. The second chooses what to see.

1. Choose **Photo + normals** or **Photo + depth**, then a region. Use
   **1:1** and pan. **Inspect a pixel** marks both sides, reports both
   16-bit values in decoded units and names the strongest normal crop.
   **Copy link** saves the build, stages, zoom, pixel and any written note.
2. **Check slopes** compares the predicted normal with a direction computed
   from adjacent depth samples using the saved lens. **Differences** colours
   disagreements above 25° red. Purple denotes an unavailable derivative.
   Keep the height and normal at those 55 pixels.
3. **Method** gives the processing record. To isolate one change, put the
   same layer on both sides and change one stage. In **Outline changes** gold
   restores visible foreground and pink removes backdrop relative to the
   original segmentation. The browser images are previews. The 16-bit
   controls above the images download the data.

| Stage | What to check |
| --- | --- |
| Full frame only | What a single prediction can see. Check finger tips and the periodic pattern in depth slopes. |
| Before corrections | The 28 registered windows and four reopened finger gaps. Check initial depth and the clipped foot. |
| Before outline check | The first depth correction with a fixed limit for each window. |
| Before local correction | Revised photo outline on both fields. Keep the same depth limit. |
| Composite | Same normals as the previous stage. Depth adjusts for the local strength of the four-cell repeat. |

## Decisions

The [capture](PHOTO-BATCH.md) and [initial comparison](PHOTO-MAPS.md)
record the window layout, calibration and repetitions. The extra capture
cost an estimated US$0.237. All subsequent operations use saved data.

**Normals.** Register overlapping directions by rotation alone. Pass the
tightest six through the larger head, hands and feet. Hold out five wide
windows. [Patrol](../../pipeline/depth/photo_fields/perimeter.py) every
point on the contour against RGB. A connected silhouette still cut 55
pixels into a foot and included a band of background between the legs.
The continuous colour transition supports restoring 5,071 foot pixels
and removing 915 backdrop pixels in addition to the earlier 266 at four
finger openings. One weak run of 56 points remains at a shadowed foot.
It lacks consistent evidence to move the outline.

[Before and after the foot check](http://127.0.0.1:5204/references/?person=orla&geometry=3575c3b8f9025fef220c37d7fb327f3711b697f887001ca3314d2a6b26222690&a=ece0d15e8296d3d2503773bb8b409f14854fb8563982fa3ce7876b6c2b300061&b=2d04e120df790434ce7224489732579c170c1c28467ae9b0b0b85795889e006b&region=Fit&l=normal&r=normal&native=1&x=0.13190400&X=0.13190400&y=0.43751506&Y=0.43751506&z=0.9&Z=0.9) · [See the restored footprint](http://127.0.0.1:5204/references/?person=orla&geometry=3575c3b8f9025fef220c37d7fb327f3711b697f887001ca3314d2a6b26222690&a=2d04e120df790434ce7224489732579c170c1c28467ae9b0b0b85795889e006b&b=2d04e120df790434ce7224489732579c170c1c28467ae9b0b0b85795889e006b&region=Fit&l=colour&r=outline&native=1&x=0.13627325&X=0.13627325&y=0.43290963&Y=0.43290963&z=1.52&Z=1.52)

[Re-read the original cells](h3_photo_refine.py) near those changes with
the camera fits frozen. Only 663 existing normal directions change. Beyond
the 20-pixel margin the directions and the fixed-limit depth match the
earlier pair bit for bit. Both final maps cover all 10,808,531 foreground
pixels without nearest-neighbour extension or fallback to the body.

**Depth.** Start with four translated whole-body readings. Fit a scale,
offset and slow correction to each Z crop. Preserve measured local relief.
[Subtract the measured cyclic component](../../pipeline/depth/photo_fields/period.py)
at period four in x minus y. Its local strength comes from the difference
between translations. Shared relief cancels in that difference. Two
four-cell sums weight the phase estimates. No low-pass filter is applied
to the height map. Check the first four offsets against the other twelve
before combining them. The 95th percentile of the derivative difference
near the boundary falls at all five sites. Units below are millionths of
the predictor’s raw Z unit per detector cell.

| Region | Before correction | Fixed limit | Local limit |
| --- | ---: | ---: | ---: |
| Head | 37.97 | 35.33 | 31.52 |
| Image-left hand | 23.85 | 17.35 | 13.67 |
| Image-right hand | 24.25 | 19.23 | 15.34 |
| Image-left foot | 30.32 | 26.28 | 22.11 |
| Image-right foot | 35.97 | 29.49 | 25.62 |

**Agreement.** [Audit every supported pixel](photo-perimeter.json) with
both adjacent-axis derivatives. The 25-pixel band uses a square footprint.
This measures compatibility of two predictions on one photo. They can make
the same mistake. Local depth correction improves repeatability much more
than it changes median direction agreement.

| Area | Compared | Median | 95th percentile | Above 25° |
| --- | ---: | ---: | ---: | ---: |
| Interior | 9,636,286 | 3.02° | 7.94° | 11,942 |
| Boundary band | 1,172,190 | 3.34° | 17.31° | 19,119 |
| Entire figure | 10,808,476 | 3.05° | 8.71° | 31,061 |

At the [marked finger overlap](http://127.0.0.1:5204/references/?fields=3575c3b8f9025fef220c37d7fb327f3711b697f887001ca3314d2a6b26222690&native=1&x=0.28624467&X=0.28624467&y=-0.09671385&Y=-0.09671385&z=2.1&Z=2.1&mx=5240&my=3460&on=b&l=normal&r=slope), separate hand and
finger crops put the strongest local depth step within one pixel on all
31 rows, exactly coincident on 20. At (5240, 3460) to (5241, 3460) the
steps are −5.57 and −3.79 mm. The composite gives −4.91 mm. Keep a possible
occlusion visible. Its height, the order of the fingers and the real shape
behind the blue edges remain uncertain. Neither skin pores nor the shape of
a hidden surface can be validated here. See [the paired colour controls](PHOTO-EDGES.md) before treating a line as relief. Keep the front open.

## Trace a shared pixel

**Check slopes** shows the recorded normal on the left. The right side
reports the direction derived from the float depth map and the angle
between those directions. Each readout belongs to that panel’s stage.
Compare at the same stage to interpret the difference. **Differences** shows
the same numerical check on its colour scale. The [pixel index](photo-inspector.json)
checks the counts in all five stages. Calculating slopes from the rounded
PNG or a screenshot can give a different result.

Mark a composite pixel and use **Copy link**. Pass that URL as a single
quoted argument to [the local trace](h3_photo_trace.py) with `--link`, or
supply pixel coordinates directly. The script parses the link offline
and verifies the composite and source measurements. It prints JSON without
saving notes or changing the study.

```sh
THRUM_OFFLINE=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python proof/83-body/h3_photo_trace.py --point 5240 3460 --point 5241 3460
```

At the first point the predicted direction is (0.656, 0.608, 0.448).
Depth gives (0.761, 0.632, 0.148), 18.34° away. At the second point the
difference is 22.45°. The hand and finger readings carry 62.79% and 37.21%
of the weight in each field at these two points. They use different
measurements. The crop weights come from resolution, framing and support.
Individual votes show the registered sensor coordinate, coverage, rotation
before and after, and calibrated heights before and after the periodic
correction. `rawZ` is the bilinear Z after reversing sensor shifts and
combining repeat readings, in the predictor’s own units.

Other useful probes are (3982, 7949) on the restored foot, (2832, 4478)
in the corrected leg gap and (491, 3485) in a reopened finger gap. The
first has contributions from the ankle, foot and toes. Both gaps have none.

## Offline files and replay

Use `.cache/body83/photo-maps/front/2d04e120df790434/` and verify
[the saved identity](photo-front.json). Only receipts and code are in Git.
The private `readme.json` pins the files. Both `.npy` arrays are float32,
indexed by row then column. Load the PNGs as linear unsigned 16-bit samples.
Use `outline.png` to identify the subject and exclude all-zero background
before conversion. Cast to float before subtracting.

- `normal.npy` or `normal16.png` gives RGB pointing right, up and toward
  the camera. Normalise `(RGB - 32768) / 32767`.
- `depth.npy` or `depth16.png` gives metres toward the camera. Decode
  `(value - 32768) * 0.25 / 32767`. Absolute scale assumes 1.71 m.
- Maximum encoding errors of 0.00151° and 3.815 μm concern storage only.
  The input measurements have substantially greater uncertainty.

With the saved private inputs, run from the project root. The first check
reads the frozen export, the five viewer stages and all 249 numerical tiles.
It also verifies the five sets of slope tiles. The rebuild recomputes the study and verifies the hashes. Add `--archive`
to rebuild the [previous viewer](photo-front-v1.json) as well.

```sh
export THRUM_OFFLINE=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python proof/83-body/h3_photo_finish.py --check
.venv/bin/python proof/83-body/h3_photo_finish.py --rebuild --check
.venv/bin/python -m unittest tests/test_body_photo_batch.py tests/test_body_photo_fields.py tests/test_body_photo_delivery.py
```

With the [shared viewer](http://127.0.0.1:5204/references/) running,
`h3_photo_browser.py` exercises downloads, stage changes and link restoration
in Chromium. Pass `--browser` with the local Chrome path if needed.
No model download, remote call, sculpt update or new camera is involved.
