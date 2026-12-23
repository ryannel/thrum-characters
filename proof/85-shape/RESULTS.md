# Results after freeze 7227cdd

Mean absolute error in mm on the opposite profile. These are agreements with generated contours in a nominal eye gauge. Each sheet was generated from a front and has shared camera calibration. The two sides can repeat the same mistake. The columns use the same subdivided cage. Direct neural surfaces in compare.jpg cover only visible pixels and have no rear surface.

| Name | Control | Neural local relief | Left outline | Both |
|---|---:|---:|---:|---:|
| Mara | 1.686 | 1.377 | 1.205 | 1.295 |
| Ivar | 1.323 | 1.259 | 1.414 | 1.704 |
| Orla | 3.612 | 2.401 | 1.905 | 1.551 |
| Arun | 3.284 | 2.381 | 1.728 | 1.503 |
| Ren | 1.656 | 1.440 | 1.526 | 1.493 |
| **Dev mean** | **2.312** | **1.772** | **1.556** | **1.509** |
| Sanaa | 3.298 | 3.312 | 1.537 | 1.940 |
| Lev | 7.383 | 6.714 | 5.173 | 4.499 |

Use left outline as an editable study layer. It transferred on both holdouts and regressed Ivar. The left-only and mixed fits have similar development averages, with opposite rankings on the two holdouts. There is no consistent case for depending on the noncommercial model in the master. The single-image raw MoGe-3 beat MoGe-2 on both views of every person but had missing nostril surfaces, flat outer ears, terracing and no back. Its unrigged depth plus slopes result for Sanaa (1.316 mm right) was more accurate than all four rigged fits. The gap between observations and articulation deserves a separate transfer study.

## Reopening the editable layer

Run in bash after the README with both sets.

```sh
people="mara ivar orla arun ren sanaa lev"
.venv/bin/python proof/85-shape/layer.py $people
STUDY=85 node proof/84-take/check.mjs $people
.venv/bin/python proof/85-shape/serve.py
# Separate shell, same variable
MOVIE=1 .venv/bin/python proof/85-shape/film.py $people
.venv/bin/python proof/85-shape/frames.py $people
```

[Profile toggle](http://127.0.0.1:5285/?asset=layer&person=lev). Under .cache/shape85/NAME, open take.blend and adjust Body → Shape Keys → Profile. The master has a reversible rest layer. Only the left.npy delta is applied. The study runtime is roundtrip.glb. Its base cage is coarser than the analysis subdivision in fit.jpg. layer.jpg compares the coarse exported cage with Profile off and on. take.mp4 shows a single 168-frame pass at 24 fps and film.jpg samples the decoded file. All outputs stay local.

The first Blender export reported nine validator warnings per subject (hierarchy and tangents). Removing the redundant armature object and exporting tangents fixed them. An independent Three.js test exposed that Blender cleared Profile in the second action despite a default of one. The exporter now inserts a constant channel in the temporary copy only. All seven re-exports passed validation with zero warnings and errors, kept Profile at full strength on both clips at 120 Hz, retained jaw motion and reproduced the study 84 ankle and shoe metrics. The browser allows manually overriding the layer, so that assertion uses a separate loader. The first review script accidentally framed the torso by omitting the distance argument. Corrected and rerendered. Visible weaknesses include a faceted skull, missing temple colour, no independent gaze, wide stance, stiff fingers and jaw, truncated ear forms and no hair. No hero pass.
