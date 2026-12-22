# Is that the toe or its shadow?

[Before and after](http://127.0.0.1:5204/sculpt/?walk=16712911cf3ee55a2162fbcad5a1b58a3f33e16d79b006b67e7f5298f6d72f98&run=contact&mode=clay&before=1&versus=narrow&region=foot0&x=0.2195&y=0.4564&z=23) · [Big toe against the photo](http://127.0.0.1:5204/sculpt/?walk=16712911cf3ee55a2162fbcad5a1b58a3f33e16d79b006b67e7f5298f6d72f98&run=contact&mode=clay&region=foot0&x=0.1815&y=0.463&z=24) · [Same gap on the other foot](http://127.0.0.1:5204/sculpt/?walk=16712911cf3ee55a2162fbcad5a1b58a3f33e16d79b006b67e7f5298f6d72f98&run=contact&mode=clay&before=1&versus=shadow&region=foot1&x=-0.176&y=0.461&z=24) · [Other foot at 13×](http://127.0.0.1:5204/sculpt/?walk=16712911cf3ee55a2162fbcad5a1b58a3f33e16d79b006b67e7f5298f6d72f98&run=contact&mode=clay&region=foot1&x=-0.182&y=0.444&z=13) · [All measured points](http://127.0.0.1:5204/sculpt/?walk=16712911cf3ee55a2162fbcad5a1b58a3f33e16d79b006b67e7f5298f6d72f98&run=contact&qa=06e75dfbbbd5b1a5c4f5dfee5fbec32d7aed03af689627a90cddf283a23b3c4c&mode=clay&panel=quality&band=0&region=foot1&x=-0.182&y=0.444&z=13)

**Keep the contact boundary for the next comparison. Leave it editable.** The line under the toes follows a cast shadow. Carrying it into the hollow leaves a narrow shelf. A dark gap between adjacent toes can also contain real floor. Recovering that opening improves the silhouette. This view alone cannot recover the sole, hidden toe order or toenail relief.

## Same camera, same five windows

Use [half the estimated perspective](LENS.md), 3 mm reach and the four hand splits throughout. [Floor normals](h3_sensor_fit.py) compares tight predictions to the floor direction outside each foot below the ankle. Rejection needs a path to air, because the top of a foot can also point up.

[Edge only](h3_sensor_margin.py) leaves that entire mask fixed. It finds a crossing between adjacent points from the original colour and tight normals. [Contact](h3_contact_review.py) tests the crossings on a one-cell margin around the floor estimate as well. A foot needs contrasting interior and background colours. A field without such separation keeps the existing outline. The colour rule belongs to this warm subject on a neutral floor. No new depth is inferred from intensity.

## Check the reloaded outline at native resolution

The [110 approximate marks](contact-marks.json) come from the colour pane of four 23× and 24× inspections, 56 in one foot and 54 in the other. The [distance check](h3_contact_checks.py) projects the actual exterior segments of the exported mesh through the fitted camera onto the 5,632 × 8,448 exposure. It measures the shortest distance to each observed point in source pixels. The solver never receives these coordinates. They were used in development, so they are neither independent labels nor evidence of depth accuracy. A one-way distance alone cannot detect an extra spur. Inspect both contours.

| Outline | Median px | 95th percentile px | Worst px | Within 2 px | Over 4 px | Dropped predictions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Short reach | 6.36 | 25.61 | 43.11 | 8 | 82 | 77 |
| Floor normals | 3.29 | 5.60 | 6.60 | 13 | 36 | 487 |
| Edge only | 2.13 | 4.39 | 5.62 | 52 | 9 | 487 |
| Contact | 1.63 | 3.46 | 6.83 | 70 | 2 | 555 |

Contact removes a visible shelf and improves most of the marked edge. It has a worse single maximum than Edge only and still leaves a notch on the outer toe. Its projected mask excludes 2,379 points, including 555 with predictions. Those 555 fail all three scores. Of the original 624,446 observations, 62.756% pass both 1 mm and 5° against 62.762% with Short reach. All three pass at 56.567% for both. The improvement is local. The conflicting depth observations and uncertain footprint still prevent a lock.

## Replay

Use the [camera inputs](LENS.md#offline-replay). The comparison checks the original registration, projected winding, open topology, intersection and first-hit tests before opening the wider windows. All measurements are from local files.

```sh
THRUM_OFFLINE=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python proof/83-body/h3_contact_review.py --check
THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_contact_checks.py --check
THRUM_OFFLINE=1 .venv/bin/python -m unittest tests/test_body_contact_outline.py
```

[Measured fits](contact-fit.json) · [Per-foot results](contact-checks.json)
