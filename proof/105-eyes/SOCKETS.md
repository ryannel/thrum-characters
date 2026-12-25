# Moving lids on two more heads

25 December 2026. **A shared moving lid and lining cleared the sampled contacts on both development heads. The eye openings still lose likeness in the turned views.** Do not promote this change as a character fit. [Why the camera matters](REGISTRATION.md). [How the optical assembly works](MASTERS.md).

## Start with the failures

Reopen the original development [fixtures](../101-alignment/TRANSFER.md). In 192 poses across the two heads the stock rig has contacts in the eye region in every case. Simply installing the optical assembly leaves the same count. Patches of visible sclera show through some closed lids. Inspect `dshow1/fixturea.jpg` and `fixtureb.jpg` under `.cache/review105`. Keep the two tessellations separate, including the actual triangulation of the evaluated rig. Leaks use a separate rendered opening check.

Rebuild the pocket at the pre-registered globe centres, using [the socket solver](../../pipeline/harness/socket.py) without any second camera registration. Globe collisions decline but the layers of the skin can still cross each other. In A, 26 of 48 coarse poses and six of 48 fine ones still have contacts. Applying a local clearance optimizer to these already folded surfaces moves some vertices almost 10 mm and leaves intersections. Reject both.

Instead, move one previously tested, complete lid system onto each [same-topology fixture](template105.py). This uses private geometry from `.cache/sculpt98/E/contour4Skin`, held to the same R&D restrictions as the earlier studies. The centre, corner axis, scale and shift come from the front neutral and the target rig. Keep the internal lining, taper the outer join and transport the displacements as well as rest positions. Eye pivots move with their sockets. A blink correction acts on each relevant channel. Gaze-induced skin motion decays with the square of the remaining opening. Six of 192 cases still fail. Without the blink interaction 89 fail.

[Remove individual contributions](isolate105.py) while keeping the others fixed. In the first six failures, removing the gaze-induced **skin** motion clears all six. Removing the corresponding rotation of the globe clears just one. Inspect the left lower lining in the combined up and side glance. Do not prescribe a smaller globe based on the location of one contact.

## Interactions

* [The gaze response](../../pipeline/harness/lid_arc.py) rotates the upper and lower margins by different fractions of angular travel about the globe, fixing the corners. The [eyelid study by Evinger and colleagues](https://pubmed.ncbi.nlm.nih.gov/1993591/) and [work on animatable eyelid geometry](https://doi.org/10.1145/3680528.3687583) motivate treating gaze, blink and surface contact together. The gains here are design parameters, without measured subject-specific motion.
* [Share part of the tangential motion](../../pipeline/harness/tarsus.py) of the visible strip with its lining while keeping radial motion. This is a geometric constraint, without a physiological model of muscle force or stiffness.
* Substitute a transverse to vertical globe diameter ratio of 24.2 / 23.7 based on [Bekerman and colleagues](https://pubmed.ncbi.nlm.nih.gov/25431659/). This population prior only tests sensitivity to shape. It changes the corneal support width as well. Two coarse failures return until the plateau is widened from 1.5 to 1.7 radii on the cage.
* [Test after reopening](stress105.py). Two subjects, three resolutions and four action presets. Each has 70 ordinary, 40 extreme and eight extra gaze and blink combinations. Flag either tessellation having a contact, an exposed opening above 0.12 mm² at closure, or a globe or interior rigid deviation above 0.002 mm. This is an orbital check at fixed samples. It cannot certify the mouth, subframes, optical quality or likeness.

| Trial | Failed poses of 2,832 | Seconds |
| --- | ---: | ---: |
| Gaze arcs | 17 | 337.30 |
| Add 60% lining tether | 15 | 348.41 |
| Reduce tether to 25% | 10 | 351.06 |
| Same, revised equator and cage plateau | 0 | 351.17 |
| Above plus first frontal fit | 0 | 349.16 |
| Above with alternative frontal registration | 0 | 337.62 |

## A mechanical pass can still miss the expression

The existing [performance fit](../../pipeline/harness/performance.py) suppresses blink and widening if a classifier prior is below 0.08. This prevents widening for both brow actions here. [Measure the actual opening](aperture105.py) instead. At 13 fixed columns in each frontal eye compare both margins to direct and mirrored landmarks. [Estimate](../../pipeline/harness/eyelid_fit.py) blink or widening, plus squint, using finite responses measured from the rig. Fit neutral first. Include 40% of its residual in the action goal to retain some relative movement. Require better combined fit on re-evaluation without losing more than 0.16 nominal mm on either eye. Save custom properties, controls and digests, then reopen. This exploratory fit still uses the weak B neutral observation where individual columns agree. The independent score excludes weak observations.

| Original registration | Accepted eyes | Opening height MAE, nominal mm | Overlap Dice |
| --- | ---: | ---: | ---: |
| A front | 8 | 1.92 → 0.50 | 0.821 → 0.883 |
| A turn | 8 | 1.47 → 1.00 | 0.719 → 0.689 |
| B front | 7 | 1.22 → 0.85 | 0.834 → 0.860 |
| B turn | 3 | 1.19 → 1.44 | 0.793 → 0.791 |

These are before and after the frontal fit on the mechanically improved sockets. Compare to the original stock openings in the turned views, Dice 0.774 and 0.863. Using unwarped images changes the fitted front Dice to 0.890 and 0.886, with turns at 0.732 and 0.801. A separate dense camera trial gives 0.884 and 0.884, with turns at 0.734 and 0.802. Both experimental camera trials include unreliable exposures described in the [registration audit](REGISTRATION.md). Better alignment alone does not erase the deficit. Keep these diagnostic. The controls can be safe and the socket prior can still overwrite individual character. These two subjects are development data. Neither Sanaa nor Lev was opened.

## Offline replay

Start with the [local settings](README.md#reproduce) and pinned fixtures. New labels produce separate results. The command with `anchors2` needs the [registration replay](REGISTRATION.md#offline-replay). The only new files are local experiments. No service or rental cost.

```sh
$p -m unittest tests/test_eyelid_fit.py tests/test_entrance.py tests/test_head_motion.py tests/test_pupil_visibility.py
$p $s/socket105.py socket1
$p $s/plate105.py socket2
$p $s/plate105.py socket3 --refine --coupled
$p $s/template105.py socket4
$p $s/template105.py socket5 --uncoupled
$p $s/isolate105.py joint1 --source socket4
$p $s/template105.py socket6 --arc
$p $s/template105.py socket7 --arc --from-ring 7
$p $s/template105.py socket8 --arc --tether 0.6
$p $s/template105.py socket9 --arc --tether 0.25
$p $s/template105.py socket10 --arc --tether 0.25 --equator
$p $s/template105.py socket11 --arc --tether 0.25 --equator --coarse 1.7
$p $s/devlight105.py socket1 dshow1
$p $s/devlight105.py socket6 dshow6
$p $s/stress105.py spread1 --source socket6
$p $s/stress105.py spread2 --source socket8
$p $s/stress105.py spread3 --source socket9
$p $s/stress105.py spread4 --source socket11 --gate
$p $s/aperture105.py contour1 socket6 socket9
$p $s/track105.py trace1
$p $s/track105.py trace2 --poses raw
$p $s/track105.py trace3 --poses anchors2
$p $s/devlight105.py trace1 dtrace1
$p $s/devlight105.py trace3 dtrace3
$p $s/stress105.py spread5 --source trace1 --gate
$p $s/stress105.py spread6 --source trace3 --gate
$p $s/aperture105.py contour2 socket11 trace1
$p $s/aperture105.py contour3 socket11 trace1 trace2 trace3 --poses raw
$p $s/aperture105.py contour4 socket11 trace1 trace2 trace3 --poses anchors2
```

Initial pair 69.41 s, direct socket 33.59 s, refinement 130.63 s. Template builds 28–31 s, relit panels 10–14 s, isolation 2–7 s, new front controls about 7 s, comparisons 18–28 s. Local concurrent work. The extra `--from-ring 7` experiment retained the same coarse failure as `socket6`.
