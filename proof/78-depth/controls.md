# Geometry controls and rig checks

[Study](README.md) · [Commands](reproduction.md) · [Orla](orla/README.md) · [Arun](arun/README.md)

## Known geometry

Each target is representable in its declared displacement basis. Render the maps, set the precision, then give the solver only the start mesh, basis, cameras and depth samples. The solver receives neither the answer nor target vertex correspondences. The final depth comes from positions read back from the exported GLB. The first four cameras are level. Each fifth camera is a different off-grid yaw and pitch, withheld until evaluation.

The one-pixel erosion applies only at the outside silhouette. Interior occlusion edges stay in the test. [A second rasteriser](control.py) evaluates triangles in double precision at integer pixel centres. For each camera measure the largest discrepancy against the source raster. Repeat after rounding coordinates to float32 metres, and after moving the stored coordinates to their adjacent lower and higher representable numbers. The larger of those four maxima plus the direct discrepancy covers the two passes. These are empirical precision measurements on the clean targets. They are separate from the tolerance for real maps.

Start gives the percentage already within the per-camera limit before fitting. Every pass requires a hit and an in-tolerance measurement at **every** valid pixel. All distances in the table are model mm.

| Target | Camera | Start % | Within / valid | Median | P95 | Worst | Limit |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [500 independent displacements](control/head.json) | front | 0.0 | 44,180 / 44,180 | 0.0000000 | 0.0000076 | 0.0001163 | [0.0002250](control/precision.json) |
| [500 independent displacements](control/head.json) | left | 0.0 | 55,766 / 55,766 | 0.0000000 | 0.0000076 | 0.0000658 | [0.0002590](control/precision.json) |
| [500 independent displacements](control/head.json) | rear | 0.0 | 44,180 / 44,180 | 0.0000000 | 0.0000095 | 0.0001125 | [0.0002324](control/precision.json) |
| [500 independent displacements](control/head.json) | right | 0.0 | 55,766 / 55,766 | 0.0000000 | 0.0000076 | 0.0001612 | [0.0002111](control/precision.json) |
| [500 independent displacements](control/head.json) | held | — | 48,399 / 48,399 | 0.0000000 | 0.0000095 | 0.0001488 | [0.0002517](control/precision.json) |
| [18 controls on the subdivided head](control/hm-head.json) | front | 71.3 | 69,013 / 69,013 | 0.0000000 | 0.0000095 | 0.0009308 | [0.0018168](control/hm-precision.json) |
| [18 controls on the subdivided head](control/hm-head.json) | left | 73.9 | 80,685 / 80,685 | 0.0000000 | 0.0000095 | 0.0002251 | [0.0006729](control/hm-precision.json) |
| [18 controls on the subdivided head](control/hm-head.json) | rear | 57.9 | 69,012 / 69,012 | 0.0000038 | 0.0000076 | 0.0002421 | [0.0008132](control/hm-precision.json) |
| [18 controls on the subdivided head](control/hm-head.json) | right | 74.2 | 80,717 / 80,717 | 0.0000000 | 0.0000076 | 0.0004139 | [0.0007225](control/hm-precision.json) |
| [18 controls on the subdivided head](control/hm-head.json) | held | 73.0 | 77,192 / 77,192 | 0.0000000 | 0.0000076 | 0.0001602 | [0.0003619](control/hm-precision.json) |
| [2,756 independent cage sites](control/bounded.json) | front | 4.5 | 121,618 / 121,618 | 0.0000000 | 0.0000095 | 0.0008698 | [0.0042961](control/free-precision.json) |
| [2,756 independent cage sites](control/bounded.json) | left | 1.3 | 142,228 / 142,228 | 0.0000000 | 0.0000095 | 0.0004902 | [0.0013550](control/free-precision.json) |
| [2,756 independent cage sites](control/bounded.json) | rear | 3.3 | 121,628 / 121,628 | 0.0000038 | 0.0000095 | 0.0002022 | [0.0019579](control/free-precision.json) |
| [2,756 independent cage sites](control/bounded.json) | right | 1.1 | 142,223 / 142,223 | 0.0000000 | 0.0000076 | 0.0003700 | [0.0009916](control/free-precision.json) |
| [2,756 independent cage sites](control/bounded.json) | held | 2.6 | 132,366 / 132,366 | 0.0000000 | 0.0000076 | 0.0002747 | [0.0009174](control/free-precision.json) |

* The [first test](control.py) adds a smooth shape change and a small bump on an irregular triangular ellipsoid. Moving the bump coefficient by 3.5 mm changes the tallest sampled site by 2.314046 mm. The re-imported result measures 2.314042 mm. The largest displacement error in this intervention is under 0.000008 mm.
* The [second test](hm08.py) uses the HM08 subdivision stencils and skin export. Controls cover the bridge root, tip, both wings, lid margins, lips, philtrum, cheeks, chin, jaw, ears, back and crown. Changes in visibility and the subdivision surface are part of the test.
* The [third test](free.py) uses the same protected head directions as the portrait solver. The starting mesh determines which controls see at least one square mm of incidence-weighted data. The solver can vary those 2,756 sites independently. The largest starting vertex change is 1.606 mm. All three correct-start checks move by exactly zero.

### A failed clean control

With the undamped driver, a change of first hit on a weakly observed triangle can send the next update outside its linear approximation. The large [free-cage test diverged](control/free.json). It failed all four views. The failed GLB is isolated from the viewer. The [bounded driver](../../pipeline/depth/optimize.py) uses the same range derivative and changes the trial step. It renders again before acceptance, assigns missing samples the maximum loss, and adjusts diagonal damping. It uses no target vertex positions. The [second run](control/bounded.json) used exactly the same cameras, target, start, basis and precision file. Maximum remaining vertex error before export was 0.00000483 mm.

The [same bounded driver on the first control](control/transfer/head.json) passes all main and held rays, with the original precision file unchanged. These controls isolate range reconstruction. The photographic fit uses the same first-hit Jacobian and normal equations with a different update policy, landmark restrictions, a shape prior, contacts, and noisy normal and contour observations. Success on clean ranges does not certify those additional operations.

### What the photographic regularisation costs

The [bias experiment](bias.py) starts the production cage update from the unmodified template on the same clean free-cage maps. It keeps the standard relative displacement, strain and bending penalties, the four cage iterations, range robustifier and anatomical directions. It omits estimated landmarks, normals, outline constraints, eye inserts and finishing. The zero-noise reference lets us isolate bias in that update. Its correct-start run has zero motion.

The first row group uses the actual regularised result. The second keeps the estimated displacements on the 2,756 permitted directions of the clean control, setting unsupported changes back to rest. The last continues from that estimate using bounded range steps in the same basis without the photographic prior. Every stage is exported, read back and tested. Large isolated maxima occur at depth discontinuities even with submillimetre median error.

| Stage | View | Within / valid | Median mm | P95 mm | Worst mm |
| --- | --- | ---: | ---: | ---: | ---: |
| regularized | front | 9,267 / 121,618 | 0.0647202 | 0.4460373 | 88.9379730 |
| regularized | left | 3,141 / 142,228 | 0.0564728 | 0.2589970 | 20.8909149 |
| regularized | rear | 8,937 / 121,628 | 0.0490189 | 0.2894936 | 10.8100376 |
| regularized | right | 2,454 / 142,223 | 0.0554352 | 0.2296677 | 18.8387775 |
| regularized | held | 2,906 / 132,366 | 0.0623016 | 0.3722153 | 117.5521545 |
| inBasis | front | 9,513 / 121,618 | 0.0646954 | 0.4528198 | 32.5439110 |
| inBasis | left | 3,213 / 142,228 | 0.0564461 | 0.2606964 | 20.8909149 |
| inBasis | rear | 8,937 / 121,628 | 0.0490189 | 0.2894936 | 10.8100376 |
| inBasis | right | 2,518 / 142,223 | 0.0554085 | 0.2301636 | 18.8387775 |
| inBasis | held | 3,665 / 132,366 | 0.0620041 | 0.3752937 | 117.5521545 |
| continued | front | 121,618 / 121,618 | 0.0000000 | 0.0000095 | 0.0008698 |
| continued | left | 142,228 / 142,228 | 0.0000000 | 0.0000095 | 0.0004902 |
| continued | rear | 121,628 / 121,628 | 0.0000038 | 0.0000095 | 0.0002146 |
| continued | right | 142,223 / 142,223 | 0.0000000 | 0.0000076 | 0.0003700 |
| continued | held | 132,366 / 132,366 | 0.0000000 | 0.0000076 | 0.0002747 |

[Recorded steps](control/bias.json) · [Terminal output](checks/bias.txt) · [GLB validation](checks/glb-measured.txt)

The photographic update alone fails this clean precision test. Removing its shape prior allows an exact recovery on these mutually consistent maps. Doing so indiscriminately on contradictory real captures would also give inconsistent ranges more influence.

## Labels, scales and incompatible data

First evaluate the right shape through deliberately wrong poses or an incorrect range conversion. Then start again with the wrong shape, correct the affected calibration only and solve. The camera test estimates a rigid weak-perspective projection from 17 noncoplanar fiducials. Ten more are held out. The range test uses a global positive scale and offset on separate fiducials. These controls assume known correspondences. They do not measure the reliability of facial landmark detection.

The last two tests include an extra copy of the front with a 3 mm discrepancy on an 11 by 9 pixel rectangle beginning at (166, 154). On the correct shape, the median and P95 on that conflicting view are both zero. Its connected 99-pixel failure still rejects the case. Fitting both maps also fails. Each cell reports agreeing pixels divided by valid pixels.

| Test | Front | Left | Rear | Right | Copy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Wrong poses | 0 / 44,180 | 3 / 55,766 | 0 / 44,180 | 1 / 55,766 | — |
| Recovered poses | 44,180 / 44,180 | 55,766 / 55,766 | 44,180 / 44,180 | 55,766 / 55,766 | — |
| Wrong range | 0 / 44,180 | 3 / 55,766 | 1 / 44,180 | 0 / 55,766 | — |
| Recovered range | 44,180 / 44,180 | 55,766 / 55,766 | 44,180 / 44,180 | 55,766 / 55,766 | — |
| One conflicting copy | 44,180 / 44,180 | 55,766 / 55,766 | 44,180 / 44,180 | 55,766 / 55,766 | 44,081 / 44,180 |
| Fit both versions | 35,223 / 44,180 | 52,606 / 55,766 | 44,180 / 44,180 | 54,631 / 55,766 | 35,223 / 44,180 |


| Camera | Worst held position error in px | Recovered scale | Recovered offset in mm |
| --- | ---: | ---: | ---: |
| front | 0.0000000000 | 1.310000 | -22.000000 |
| left | 0.0000000000 | 1.310000 | -22.000000 |
| rear | 0.0000000000 | 1.310000 | -22.000000 |
| right | 0.0000000000 | 1.310000 | -22.000000 |

[Control commands and output](checks/transfer.txt) · [Calibration parameters](control/transfer/head.json) · [Feasibility test and impossible constraints](control/gauge.json)

## Full-length occlusion and sampling

The [body test](body.py) uses the same camera model, basis, visibility, fusion, GLB read-back and pixel test in metres. The dressed HM08 mesh has 12,909 vertices and 25,132 triangles. The model frame stays fixed. Four 350 px/m main cameras are followed by a 45° camera, then a 2,100 px/m head crop. At left, removing the foreground sleeve exposes 4,751 torso samples at least 1 cm behind it. The oblique sees about 491 cm² of surface missed by the ring of four.

Select two control vertices by visibility on the unmodified model, before injecting geometry. The first is on the inside leg and touches 475 valid oblique samples. The other touches 61 samples in the close camera. The four main views see neither. The corrections share one 172-column system. Magnitudes below are in mm. The counts in the last columns include every out-of-tolerance ray.

![Full-length depth, occlusion and the two hidden areas](control/body.jpg)

| Fitted inputs | Leg, target 2 | Head, target 0.3 | Oblique failures | Close failures |
| --- | ---: | ---: | ---: | ---: |
| four | -0.000003 | 0.000006 | 474 | 56 |
| five | 1.999999 | 0.000006 | 0 | 56 |
| mixed | 1.999999 | 0.299984 | 0 | 0 |


| Camera | Within / valid | Median mm | P95 mm | Worst mm | Limit mm |
| --- | ---: | ---: | ---: | ---: | ---: |
| front | 61,390 / 61,390 | 0.0000000 | 0.0000279 | 0.0045821 | 0.0053942 |
| left | 36,287 / 36,287 | 0.0000000 | 0.0000298 | 0.0009723 | 0.0033502 |
| rear | 61,390 / 61,390 | 0.0000000 | 0.0000224 | 0.0009984 | 0.0031039 |
| right | 36,287 / 36,287 | 0.0000000 | 0.0000298 | 0.0014454 | 0.0033163 |
| extra | 59,827 / 59,827 | 0.0000000 | 0.0000298 | 0.0010803 | 0.0049831 |
| close | 190,692 / 190,692 | 0.0000056 | 0.0000373 | 0.0018096 | 0.0158089 |

The [first body check](control/body.json) used a 0.01 mm comparison. The [measured replay](body_recovery.py) wrote a [separate precision file](control/body-precision.json) before the bounded solve and reproduced all three bounded exports byte for byte. It started with different geometry, and the correct-start checks moved by zero. The [complete results](control/body-measured.json) include held cameras after every fit. This tests geometric observability and resolution mixing on a fixed basis. It does not fit a body from a photograph or test a production body rig.

## What the real rigs passed

Each checked export keeps the skin topology, 52 joints and the original weight arrays. Each has one connected skin. The local rig check covers neutral plus half and full excursion of left, right, nod, up and tilt. The insert test measures both eyes against the outside of the socket and tests for detached visible areas. Intended contact with interior socket geometry is outside that test.

The [continuous check](motion.py) reads the GLB and uses the actual head and neck motion in the private viewer. In head coordinates, rigid vertices do not move. Over each angular interval the vertex chord error is bounded by the maximum second derivative times the squared interval divided by eight. The swept test includes that amount in the contact margin and bounds the triangle area along the arc. It tests the head and neck patch above the fixed −148 mm cut, including moving against moving, and also the exterior against the eye inserts. Adjacent triangles sharing a vertex are exempt. Area ratios use the neutral pose.

The table aggregates only the contact and rig checks. Each link gives the full ten-view result and all angle intervals.

| Subject | Rigs | Before, unsafe | Before, detached | After, unsafe | Gap mm | Arcs | Chords | Min area | Max area |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Orla](orla/sweeps/ten-checked.json) | 12 | 12 | 0 | 0 | 0.01269 | 60 | 660 | 0.525 | 1.535 |
| [Arun](arun/sweeps/ten-checked.json) | 10 | 7 | 5 | 0 | 0.01312 | 50 | 550 | 0.216 | 1.823 |

No unresolved contacts or collapsed triangles occurred on the tested paths. [Motion output](checks/sweeps.txt) · [Insertion output](checks/inserts.txt) · [GLB validation](checks/glb-inserts.txt) · [Browser tests](checks/browser.txt)

These checks do not cover jaw opening, blinking, speech, the full body motion envelope, or arbitrary compound rotations. Every new GLB is private and experimental. The publication checks remain separate.
