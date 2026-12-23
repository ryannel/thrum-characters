# Should the arm and torso be separate on the front?

Keep [Preserve folds](GRAZING.md) as the starting surface. Separating the two
visible contours helps a few normals, opens a hole when turned and leaves
the horizontal ridges behind the arm. It loses 36 joint matches on the full
front. Neither trial resolves the concealed surface.

[Rotate the right overlap](http://127.0.0.1:5204/sculpt/?walk=e7ac4ff82f143a757da8c18a9320e0076d360ab6c6f44ba375b139b59472b5ba&run=separate&mode=clay&before=1&versus=protect&light=-60&yaw=45&region=torso&x=.135&y=-.23&z=20) · [Inspect scores](http://127.0.0.1:5204/sculpt/?walk=e7ac4ff82f143a757da8c18a9320e0076d360ab6c6f44ba375b139b59472b5ba&run=separate&qa=1e53eb1bfac873e33b6e911d9dbbd871aa9cd3407e9c95c46b9df40fbbf81bd1&mode=clay&band=0&panel=quality&region=torso&x=.131&y=-.228&z=20) · [Compare from the front](http://127.0.0.1:5204/sculpt/?walk=e7ac4ff82f143a757da8c18a9320e0076d360ab6c6f44ba375b139b59472b5ba&run=separate&mode=clay&before=1&versus=protect&light=-45&region=torso&x=0.131&y=-.228&z=22)

## Evidence for an overlap

On this revised photo the earlier 14 mm depth-step test missed both sides.
Trace a path to the visible opening using an outward change in brightness
and the four-offset registered depth on the same row. Exclude blue and
silhouette pixels. The path can move one column per row. Fit a subpixel
curve and start two rows inside sustained evidence. The first longer trace
gave four inverted pairs near a tip. The shorter trace has aligned changes
on 52 of 55 rows at screen left and 52 of 53 on the right. The median depth
drops are 4.49 and 6.73 mm. These predictions share a photograph.

In two bands 14 grid samples wide, move the same 3,744 vertices in depth
and preserve changes in plane direction. Compare keeping all connections
with clipping the faces at the trace. In the split trial, penalize curvature
of inverse depth along each irregular edge independently. Leave the distance
between sides free. Do not invent a back wall. The two tips stay joined.
The 250 paired points are in consistent near/far order, with median gaps of
6.27 and 8.30 mm. None of the 502 new vertices receives an observation label.

## Measurements on exported surfaces

Within three samples of each trace, 260 left and 318 right rays have original
measurements. Depth counts use 1 mm and direction counts use 5°. Both means
the original depth and original normal pass on the same ray. The torso
prediction is a separate crop of this photo, reserved for evaluation.

| Front | Original depth | Repeated depth | Original normal | Torso normal | Both near trace | Both on full front |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Preserve folds | 79 | 193 | 227 | 153 | 32 | 417,884 |
| Joined surface | 71 | 174 | 251 | 165 | 34 | 417,843 |
| Separate edges | 74 | 138 | 295 | 204 | 48 | 417,848 |

Most of the gain is on the right. The split lowers the median angular error
there from 7.02° to 4.57°, while median original depth error rises from 3.70
to 4.38 mm. Each trial retains the same projected coverage at all 47,579,136
native pixels and the same labels. The gap only becomes obvious in orbit.
The front supplies no measurement of what lies behind it.

With the saved [underarm study](GRAZING.md) available, run from the repo root.

```sh
THRUM_OFFLINE=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python proof/83-body/h3_arm_review.py --check
```

Omit `--check` to write the local candidate in `.cache/body83/front/arm-fit.json`.
This side study never runs in the selected hollow replay.
