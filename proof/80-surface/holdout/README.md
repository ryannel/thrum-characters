# Two new faces, one recipe

[Compare the seven heads](http://127.0.0.1:5204/compare/?view=front&joined=) · [Sanaa](http://127.0.0.1:5204/work/sanaa~clean/?view=left45&normals=&surface=mesh) · [Lev](http://127.0.0.1:5204/work/lev~clean/?view=left&normals=&surface=mesh) · [Lev’s first fit](http://127.0.0.1:5204/first/lev~clean/?view=below&normals=&surface=mesh)

**Neither unseen case passed the first attempt.** Sanaa exposed a saved cut that could change on reload, then a failure to build a single closed skin. Lev exposed an underside camera nearly level with the face and a false ridge behind each ear. Both now have ten-view sculpts in the viewer. Keep them under review. The changes from here on have the benefit of seeing both people.

## What was held out

The [plan](protocol.md) and [input code hashes](frozen.sha256) precede generation. [Original attempts](first-pass.md) record the two independent portraits, the colour review, the six successful field requests including colour, the failed request, receipts and the blocked builds. Each person has one reviewed sheet, one prepared version of that sheet and matching depth and normal generations. **Original reference sheet** in the viewer opens the images. The [70-camera audit](registration.csv) records the inputs. The source images and full-resolution geometry stay in the private project cache.

## What changed

| Observation | Evidence | Shared change |
|---|---|---|
| A different number of vertices on reload | [All seven support hashes](crop-after.json), [cause and commands](reload.md) | Recreate the saved crop on the original scaffold before applying fitted positions. |
| A hidden tunnel survived solid conversion | [Rejected conversion](../checks/runs/holdout/sanaa-solid-failed.txt), [checks](../checks/runs/holdout/support-after.txt) | Only after the usual clearance pass fails, check whether a gap is inaccessible at the sampling scale. Retain the single closed component and topology checks. |
| The underside was seen as a near-level portrait | [All fourteen pole cameras](bearings.json), [camera tests](../checks/runs/holdout/registered-tests.txt) | Use the full visible head and neck support to score the independent pose hypotheses. Only Lev’s underside changed. |
| The inferred end crossed itself | [Failed export](../checks/runs/holdout/lev-rounding-failed.txt), [checks](../checks/runs/holdout/recovery-tests.txt) | Reduce the higher harmonics as the closure contracts. Keep the observed skin fixed and reject a crossed export. |
| A rear view pulled a near surface to a distant outline | [Lev’s ridge](ridge.md), [fixed native windows](lev-check160.csv) | Retain relative range across an edge even if the absolute depth filter rejects a sample. Use the same rule for all views. |
| Rear and side measurements disagree | [Camera comparison](outline-protocol.md), [edge conflicts](edge-review.md), [Arun’s ray intervals](arun-range172.csv), [Lev’s ray intervals](lev-range172.csv) | Record the conflict and continue counting all the original rays. The experimental camera realignment was rejected. |

[Development review](development.md) describes the post-repair shapes, including remaining errors. Open [Sanaa’s results](../checks/runs/holdout/recovery/sanaa/comparison.md) and [Lev’s results](../checks/runs/holdout/recovery/lev/comparison.md) for the first complete stage histories. The reports refer to immutable export keys. The live comparison can move on to a newer version.

## Reproduce

Use the [capture and offline commands](../README.md#new-portrait) for a new subject. The two existing sheets already have reviewed inputs. From the project root, inspect the plan first.

```sh
export THRUM_OFFLINE=1
D=proof/80-surface
.venv/bin/python "$D/heads.py" sanaa lev --history --plan
.venv/bin/python "$D/heads.py" sanaa lev --history --out .cache/surface80/recheck
.venv/bin/python -m unittest tests/test_scaffold_crop.py tests/test_pole_evidence.py tests/test_surface_contour_layers.py tests/test_surface_attachment.py
```

Omit `--history` for the ten-camera export and its refinement alone. Add `--show` when the intention is to replace the current work view. Keep the versioned export folders. A complete comparison requires the saved GLB, hashes, source masks, camera calibration, thresholds and matching raster reports. Missing files are failures. The static study does not promote a character to the animation viewer.

