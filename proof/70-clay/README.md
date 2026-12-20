# A neutral head on the full MakeHuman rig

[Open the local viewer](http://127.0.0.1:5199/) · [Camera map and angle checks](../71-cameras/README.md) · [Test output](checks.md) · [Frozen solver](freeze.json)

**Study only.** Both heads were rebuilt from saved pre-sculpt images, Nano Banana maps and a MakeHuman template. No Tripo geometry or new provider calls were used. The existing published cast and release checks are unchanged.

Use **Compare** at **Rest** to see the old head on the left and the latest on the right. Try **45°**, **90°**, **Above** and **Below**. Switch to **Latest** and **Bust** before **Motion**. The previous builds are static. **Body** shows the template proportions and generic outfit. Each study GLB has a skinned head and neck on a clothed 52-joint body. The body shape below the neck comes from the recipe and template. There is no full-body measurement, body motion test, facial animation, gaze control, mouth interior, hair, beard geometry or skin texture in this experiment.

**Plain** uses a lit material without contact shading or cast shadows. **Clay** adds shadows and a neutral-pose, 64-direction ambient visibility estimate in the viewer only. Rotate the light or inspect **Normals** and **Wire** to distinguish lighting from shape. The GLBs contain blank eye forms, geometry, weights and joints. Motion and display shading are viewer features.

## Matched renders

The top row is the previous head. The bottom row is the new fit. Camera, material mode and lighting are matched within each pair.

### Orla

![Orla, old head above the new skinned fit](orla/comparison.jpg)

[Outline comparison](orla/outlines.jpg) · [Poses](orla/poses.jpg) · [Scale](orla/scale.jpg) · [Lighting](orla/lighting.jpg) · [Fit report](orla/report.json) · [Audit](orla/audit.json)

The profile has a continuous jaw-to-neck transition, a rounder back of the skull and fuller lid and lip contours. Blank eyeballs make the apertures visible. They cannot establish eye likeness. All five frontal regions improved against the supplied normals. The separate lip step and final surface solve reduced the mean neutral margin gap from 0.62 to 0.16 model mm, against a 0.06 mm landmark estimate. This is a measurement within the new fit.

### Arun

![Arun, old head above the new skinned fit](arun/comparison.jpg)

[Outline comparison](arun/outlines.jpg) · [Poses](arun/poses.jpg) · [Scale](arun/scale.jpg) · [Lighting](arun/lighting.jpg) · [Fit report](arun/report.json) · [Audit](arun/audit.json)

The crown, chin outline and lower neck are smoother. Ear placement still looks high in profile and the ear folds are weak. The frontal mouth and chin lost agreement with the normal map. His beard obscures the lower face and the sparse capture lacks side maps. There is insufficient evidence to resolve the underlying chin confidently. The new fit reduced the lip margin gap from 0.64 to 0.18 model mm, against a 0.07 mm landmark estimate.

## Evidence and isolation

- **Orla dense** uses [study 68's flat sheet](../68-ten-view/README.md) and [study 69's registered maps](../69-dense/README.md). Fit on seven panels including front, both profiles, both rear quarters, back and high view. Set aside panels 2, 8 and 10, the two forward obliques and low view, with their depth and normals. The study 69 baseline previously used the full sheet. These panels are held out of the new fit only.
- **Arun transfer** uses the first four-view sheet plus the separate frontal image, mask, depth and normals. Fit on the separate front and the side and rear outlines. Set aside the sheet front. It is correlated with the input and has no separate depth or normals. Compare to [study 67](../67-direct/README.md).
- **Orla sparse control** repeats that sparse recipe against study 67 to help separate changes in fitting from differences in capture. [Outline](orla-sparse/outlines.jpg) · [Report](orla-sparse/report.json) · [Audit](orla-sparse/audit.json). In the sparse outline plates, only the last panel is held out. Magenta traces the previous model and teal traces the new one.
- [Preparation](prepare.py) checks receipts, separates fit and evaluation panels and records hashes. The [replay](replay.py) works in a fresh directory with template assets, solver code, fit observations and a reduced recipe. It excludes prior meshes, held pixels, Studio directories and published assets. The code and template fingerprint was frozen before the Arun transfer and evaluation. Both main outputs reproduced byte for byte in a second isolated run. The two subjects share the same solver. Neither is a previously unseen identity for the wider project.

## How the solve works

1. Start on the connected HM08 mesh. Use the frontal landmarks and recipe pupil span to establish a frame and scale. Fit a separate orthographic camera for each panel, with bounded pose priors, translation and one scale. Angles such as the high and low initial guesses are assumptions. Preserve the actual solved cameras in the reports.
2. Check map silhouettes against each colour mask independently. Skip unusable fields. Determine normal signs against the common initial surface. Fit broad volume from multi-view outlines and relative depth. Integrate the visible tangent planes and limit local strain during subdivision. Facial hair evidence reduces the weight given to the covered jaw. The resulting confidence was 1.00 for Orla and 0.04 for Arun.
3. Test measured ear placement, rim, profile, lid, lip and normal corrections with zero, half or full steps. Score comparable channels by relative error and reject unsafe steps. Keep the smaller change on a tie. For example, side normals supported a partial ear alignment on dense Orla. Both sparse runs chose no alignment. The neutral lip step measures the opposed margins and respects a measured opening.
4. Subdivide the fitted body, bind the clothes, preserve head and neck influences when limiting weights and check the exported joints and inverse binds. [Read back the GLBs](audit.py) to compare visible skin at common cameras. Fit and evaluation observations remain separate.

## Quantitative comparison

Lower is better. Distances use **model mm** based on the recipe pupil span. Generated depth is relative and receives a per-view scale and offset. The scores quantify agreement with generated observations. Physical accuracy remains unknown. Contour is a bidirectional outline distance excluding the cropped base. The summary averages mean and median equally, then weights views equally. Face normal error weights the five front regions equally. The audit JSONs also retain per-view means, medians, p90, regressions and missing channels.

| Comparison | Contour mm | Normal error ° | Relative depth mm | Face normal error ° |
| --- | ---: | ---: | ---: | ---: |
| Orla dense, fit | 1.800 → 0.983 | 11.83 → 9.82 | **3.948 → 4.042** | 16.99 → 13.21 |
| Orla dense, held | 1.836 → 1.301 | 14.15 → 12.70 | 4.756 → 4.373 | — |
| Arun sparse, fit | 3.752 → 2.050 | 16.39 → 15.20 | **4.186 → 5.201** | 19.00 → 18.28 |
| Arun sparse, held | 4.708 → 2.920 | — | — | — |
| Orla sparse, fit | 4.799 → 0.739 | 15.24 → 11.16 | **2.308 → 2.606** | 17.65 → 13.86 |
| Orla sparse, held | 2.157 → 1.193 | — | — | — |

**Regressions** · Fit-set relative depth worsened in all three runs. On dense Orla the mean left rear-quarter contour worsened by 0.078 mm, the opposite rear-quarter normal error by 0.104° and the held nose-left oblique depth by 0.085 mm. Arun's frontal contour mean rose 0.089 mm, mouth normal error 1.93° and chin error 10.36°. Sparse Orla's chin error rose 2.45°. The audit retains the scores even where the beard obscures the skin.

**Camera sensitivity** · Re-estimating only translation and uniform scale per mesh still improves held contours for Orla dense (1.390 → 1.060), Arun (1.685 → 1.337) and Orla sparse (1.115 → 0.643). This substantially narrows the gains on Arun. A diagnostic −4° pitch reduced his latest frontal contour error from 2.609 to 1.482 mm but increased relative depth error from 5.201 to 6.393 mm. No diagnostic pose was fed back into the fit. [Orla pitch sweep](orla/sensitivity.json) · [Arun pitch sweep](arun/sensitivity.json).

## Motion and limits

The viewer moves from rest to each of five poses and back with a cosine ramp. Head and neck share rotation 62% and 38%. The [motion audit](motion.py) reads exported positions, weights and triangles at rest plus eight increments toward each endpoint. It checks the connected skin above −148 model mm separately from the suit. A sampled pass gives no guarantee between samples, for combined poses or against other garments.

| Rig | Samples | Skin self-intersections | Min to max area ratio | Highest collar contact centroid | Max visible pixels on contacting faces |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Orla](orla/motion.json) | 41 | 0 | 0.631–1.410 | −125.5 mm | 3 |
| [Arun](arun/motion.json) | 41 | 0 | 0.323–1.787 | −134.3 mm | 11 |

**Collar contact remains** near the base of both necks. The pixel proxy counts any visible part of a contacting triangle at 720 × 720, eight azimuths, rest, half and full poses. It does not measure penetration depth. Both GLBs passed structural validation with zero warnings and errors. Neither has passed a production garment or facial-animation review.

## Replay

From the repository root with the saved captures, earlier comparison GLBs, template assets, local Python environment, Node dependencies and Chrome installed, run the following. Build times here exclude preparation, comparisons and rendering. Two Orla dense runs took 30.44 and 29.65 seconds. Arun took 20.82 and 20.23 seconds. The single sparse control took 18.52 seconds.

~~~sh
export THRUM_OFFLINE=1 OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR="$PWD/.cache/mpl"
.venv/bin/python proof/70-clay/prepare.py orla --dense
.venv/bin/python proof/70-clay/prepare.py arun
.venv/bin/python proof/70-clay/prepare.py orla
.venv/bin/python proof/70-clay/replay.py orla --dense --preview --locked --repeat
.venv/bin/python proof/70-clay/replay.py arun --preview --locked --repeat
.venv/bin/python proof/70-clay/replay.py orla --control --locked
.venv/bin/python proof/70-clay/audit.py orla --dense
.venv/bin/python proof/70-clay/audit.py arun
.venv/bin/python proof/70-clay/audit.py orla --control
.venv/bin/python proof/70-clay/motion.py
.venv/bin/python proof/70-clay/sensitivity.py
.venv/bin/python proof/70-clay/light.py
.venv/bin/python proof/71-cameras/reference.py orla arun
.venv/bin/python proof/70-clay/serve.py
~~~

From a second terminal run `THRUM_OFFLINE=1 .venv/bin/python proof/70-clay/review.py orla arun` for the Chrome check and matched images. The server binds to loopback and exposes only the study files, the camera map and the required Three.js modules. GLBs and display buffers are locally generated.

For another prepared character, use `prepare.py NAME` and `replay.py NAME --repeat` without `--preview`. The output is in `.cache/clay70/NAME-sparse-result/`. The sparse input requires the concept, its front capture with matching landmarks, recipe and directly conditioned mask, depth, normals and four-view sheet with receipts. The current dense reader requires the saved study 68/69 layout and provenance. A new guided sheet should go through [camera review](../71-cameras/README.md) and separate map approval first. No command in this replay publishes a character.
