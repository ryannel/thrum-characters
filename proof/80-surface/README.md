# One hairless turnaround, one continuous head

[Compare the seven sculpts](http://127.0.0.1:5204/compare/?view=front&joined=) · [Arun’s profile](http://127.0.0.1:5204/work/arun~clean/?view=left&display=clay) · [Orla’s rear oblique](http://127.0.0.1:5204/work/orla~clean/?view=left135&normals=) · [Ten inputs](checks/runs/cast16/review.md) · [Refined results](checks/runs/refine96/observations.md) · [Per-camera changes](checks/runs/refine96/comparison.md)

[Two new people](holdout/README.md) joined the first five. Seven reviewed sheets drive the same [offline runner](heads.py). The current task is to verify the **untextured shape**. Each export is a connected, static GLB. The lighting, albedo, rig and animation pilots are separate. The private viewer labels sculpts under review. Approval for publication still goes through the project’s existing checks.

## Look at the same surface

In the project root, run `.venv/bin/python proof/80-surface/serve.py --port 5204` if the private server is stopped. It needs the local capture and export cache. No generation runs on opening the viewer.

* Choose an angle and leave it selected as you move through the numbered steps. Select **What changed** to see gains and losses of coverage and signed depth movement. Green and pink track pixels gained and lost. Gold and blue mark material that moved nearer and farther on rays hit in both fits. Motion smaller than the fixed fine tolerance is left unpainted.
* Select **Original reference sheet** to see the generation, its conditioned skin input and its map requests. The cropped images on the left always come from that person’s sheet. Inspect both **Clay** and **Normals** on the right. Every joined view uses the triangles of the exported sculpt. The black background is a display choice.
* **Inspect differences** links measured deviations to close-ups in the camera that saw them. A step can be rendered through every camera, including cameras that have yet to enter the fit. Check the input count before interpreting a match. Keep the GLB key in the status tooltip with review notes.
* **Refined** appears after step 10 when a corresponding checked refinement is available. It uses exactly the same ten inputs. The previous ten-camera shape remains selectable. A candidate from a different sheet, calibration or parent is excluded. **Raw steps** leads to the earlier layered work, whose input normals can differ from triangle normals.

## How to reproduce a sculpt

Run from the repository root with the Python environment and local captures installed. To see the offline commands without making changes, append `--plan`. The default run needs one reviewed, registered set of inputs per name. For a first registration supply a single person with `--review` as described below.

```sh
THRUM_OFFLINE=1 .venv/bin/python proof/80-surface/heads.py orla --show
THRUM_OFFLINE=1 .venv/bin/python proof/80-surface/heads.py orla arun mara ivar ren sanaa lev --history --show
```

The first command builds the ten-camera fit and its refinement. The second runs the same method for all seven with the nine earlier stages. The default names include the recipe and code revision. Keep old names for inspecting archived exports. The script prints the GLB and report paths. Each worker uses a separate directory for the subject, seed and input type. An interrupted run resumes from matching receipts. Extra stages can be costly, so use a single subject to investigate a defect. The display option affects the private viewer only.

## Which constraints the fit uses

The whole sheet establishes camera registration, the starting support and the neck opening. At each numbered step a fresh fit uses the first *n* cameras to deform that support. Later camera poses are known throughout these contribution tests. Incremental comparisons re-render both independent surfaces from the same camera. A numerical change in depth can change shading even where the width stays fixed.

The [base recipe](recipe.json) moves from the sheet front to the left ¾, crown, right ¾, left, right, back, left rear, right rear and under-jaw views. The support starts with the neutral MakeHuman topology. The solver builds a single exterior, fits projected outlines, depth boundaries and normal directions, then closes the base with a detachable inferred surface. The fitting and evaluation modules keep anatomical landmarks separate. The [section report](feature_checks.py) uses named regions exclusively to measure results.

The [default refinement](current.json) resumes the method at the second coarse remesh. It associates surface points across cameras before integrating fine direction changes. It measures width in transverse views, limits changes across depth jumps, fits fine relief and closes the removable base. The first five were measured with [this earlier refinement](experiments/v96.json) and the historical capture loader. Their results and repeatability commands below document that frozen version. The complete comparison includes this attachment. Independent fitted-surface counts make its contribution visible. No reference camera moves when changing candidates.

The [native checks](native_shape.py) reload the GLB, cast rays on the source grids and compare against fixed ranges, normals and masks. The [cast audit](assessment.py) checks file hashes, solver version, calibration and denominators before writing one row per camera. A missing measurement, a missed surface, spill and inferred area have separate counts. Read errors and coverage together. The [surface report](surface_support.py) counts physical area only once, including surfaces without measurements. [Independent replay](checks/runs/cast16/orla-repeat.json) recomputed calibration and rebuilt Orla’s unrefined sculpt from the saved inputs.

```sh
.venv/bin/python proof/80-surface/make_heads.py orla --tag repeat16 --recalibrate --stages 10 --export-all
.venv/bin/python proof/80-surface/repeat_export.py orla cast16 repeat16 --out proof/80-surface/checks/runs/cast16/orla-repeat.json
```

Orla’s [second replay](checks/runs/refine96/orla-repeat.json) used the separately rebuilt parent and the same frozen refinement. All 14 files in the replay check, including the GLB and ten native camera reports, were identical. A separate byte comparison of the geometry reports also matched.

```sh
THRUM_OFFLINE=1 .venv/bin/python proof/80-surface/finish.py orla --parent repeat16 --tag repeat96 --resume --recipe proof/80-surface/experiments/v96.json
THRUM_OFFLINE=1 .venv/bin/python proof/80-surface/repeat_export.py orla refine96 repeat96 --out proof/80-surface/checks/runs/refine96/orla-repeat.json
```

These checks establish determinism for this replay. The [observations](checks/runs/refine96/observations.md) retain the failed geometry and relief comparisons. The [experiment log](checks/runs/refine96/experiments.md) records why trial results did or did not transfer to the live viewer.

## Locating a regression

With `--history` the runner checks the exported surface at each step from all ten fixed cameras. [The five histories](checks/runs/cast16/history/exports.json) contain 50 distinct exports. [Per-view checks](checks/runs/cast16/history/per-view.csv) retain failures and [the transition log](checks/runs/cast16/history/contributions.csv) compares 2,340 pairs of matching windows. For each new input the log distinguishes its own view, earlier views that can regress, and views that have yet to enter. The scripts reject changes to the sheet, solver, GLB, camera, valid pixel counts or window between steps.

Use **Inspect differences** in the [viewer](http://127.0.0.1:5204/work/arun~clean/?view=left45&stage=5&normals=&surface=mesh&inspect=ridges&area=1). **Extra ridges** measures changes of orientation that are stronger than the reference across a 1.5 model mm chord. **Flattened edges** catches the opposite change. Inspect both on either side of a step. A displaced edge can produce both signals. Missing neighbourhoods reduce the fraction within 10°. [The local measurements](local_review.py) rank coherent errors with a 10 model mm square, independently of the face labels. Window names in the CSV refer to fixed projections in the pupil frame, used only for review.

For a slower diagnosis of one fit, [the operation trace](trace_fit.py) samples a coarser grid between solver operations and checks the final vertices against the saved geometry. In [Arun’s trace](checks/runs/cast16/arun-operations.txt) the four groups are front, left ¾, left, and left rear. Each shows median normal error in degrees, extra turns in percent, missing or flattened turns in percent, and silhouette disagreement as a percent of the window. Operations 33–36 improve the profile while increasing excess curvature in both neighbouring views. The two recess operations at 42–43 have almost no effect here.

```sh
.venv/bin/python proof/80-surface/trace_fit.py arun --tag cast16 --area positiveX-whole
```

## Inputs

The [turntable comparison](../79-turntable/measurements.md) motivated keeping the camera fixed for the eight rotations and moving it for the two steep views. The [hairless prompt](../../templates/head-turntable-bare.txt) uses the chosen portrait alone. All seven selected turnarounds use seed 137. Arun's single portrait had the existing exposure correction before generation. The rejected earlier Arun geometry sheet stays excluded. No clay guides, swaps, previous face plates or generated hair enter the fit.

The generated sheets still had a few dark lashes, light brow patches and, on Arun, stubble. The [skin preparation](../../pipeline/turnaround/skin_pass.py) works before requesting either map, at fixed pixel coordinates. It suppresses narrow fibres and brings pigment closer to surrounding skin. The process can soften fine eyelid detail. The uncovered jaw is an estimate. A repeat run produced identical prepared file hashes. Each [depth](../../templates/head-ray-depth.txt) and [normal](../../templates/head-ray-skin.txt) request used exactly its subject's prepared sheet. No hand-painted geometry or edited reference maps were used.

| Character | Front brow minus forehead lightness, two sides before | After | Evidence |
| --- | --- | --- | --- |
| Orla | +3.20, +1.37 | +0.67, −0.17 | [Skin](transfer/orla/137-skin.json) · [Source hashes](transfer/orla/137-clean-chain.json) |
| Arun | +10.83, +9.69 | +4.17, +2.19 | [Skin](transfer/arun/137-skin.json) · [Source hashes](transfer/arun/137-clean-chain.json) |
| Ivar | +3.05, +1.24 | +0.48, +0.08 | [Skin](transfer/ivar/137-skin.json) · [Source hashes](transfer/ivar/137-clean-chain.json) |
| Mara | +0.83, +3.63 | +0.91, +1.56 | [Skin](transfer/mara/137-skin.json) · [Source hashes](transfer/mara/137-clean-chain.json) |
| Ren | −4.92, −1.80 | −1.16, −0.16 | [Skin](transfer/ren/137-skin.json) · [Source hashes](transfer/ren/137-clean-chain.json) |
| Sanaa | −1.84, −2.28 | −0.05, −0.43 | [Skin](transfer/sanaa/137-skin.json) · [Source hashes](transfer/sanaa/137-clean-chain.json) |
| Lev | +3.01, +2.82 | −2.14, −1.25 | [Skin](transfer/lev/137-skin.json) · [Source hashes](transfer/lev/137-clean-chain.json) |

Values are median differences in CIELAB L* in matching strips, sampled using the same landmarks before and after preparation. Natural skin colour varies. These numbers check for pale arches and cannot establish uniform pigment everywhere. See [attempts and usage](map-receipts.json) and [manual review decisions](skin-decisions.json). The ledger leaves three charges unconfirmed. Keep explicit rejections and ambiguous failures separate. The original ambiguous request was never repeated.

## New portrait

Supply `sources/<person>/front.png` and the standard `recipe.json` in the same folder. The first command prepares a request. Submission requires an authorised `--paid` invocation outside offline mode. Keep the known portrait hash, seed and output path for the full sequence. Use `--correct` on the sheet call if the portrait needs exposure metering. The only image supplied to that call remains the portrait.

```sh
person=example
seed=137
portrait=$(shasum -a 256 "sources/$person/front.png" | cut -d' ' -f1)
.venv/bin/python proof/80-surface/atlas.py "$person" "$seed" "$portrait" sheet --variant bare
```

Inspect the generated sheet at native size, including both eyes and the underside. Reject identity, pose, layout or lighting failures. With a colour-approved sheet, `skin_review.py` prints the review hash. The skin pass preserves the original and writes a separate conditioned sheet. Inspect it again. Record a specific decision with `--retain` or `--replace` and the reason. A blocked or rejected input cannot proceed to map capture.

```sh
.venv/bin/python proof/80-surface/skin_review.py "$person" "$seed" bare
.venv/bin/python proof/80-surface/condition_skin.py "$person" "$seed" "$raw_review"
.venv/bin/python proof/80-surface/skin_review.py "$person" "$seed" clean
.venv/bin/python proof/80-surface/skin_review.py "$person" "$seed" clean --retain "$review_notes"
.venv/bin/python proof/80-surface/atlas.py "$person" "$seed" "$clean_review" depth --variant clean
.venv/bin/python proof/80-surface/atlas.py "$person" "$seed" "$clean_review" normal --variant clean
```

Here `raw_review` and `clean_review` are the corresponding printed hashes. Each generation needs an authorised `--paid` invocation to submit. A changed sheet requires fresh map receipts. With the reviewed files in place, the rest runs offline.

```sh
THRUM_OFFLINE=1 .venv/bin/python proof/80-surface/heads.py "$person" --seed "$seed" --review "$clean_review" --history --show
```

## Earlier layered experiment

The following notes describe the raw stamp, left ¾ and crown experiments. These checks isolate lost pixels during the early merge. Only the joined sculpt and its measured GLB are used to review a complete head.

The first step samples the converted range at the front pixels. The source colours encode relative range. [Conversion check](band.json) and [section](profile.json) cover the artificial contour that arose during decoding. Matching the supplied normal bytes does not make the decoded depths integrable.

The two-camera fit uses paired marks, silhouettes and texture in normal directions. On overlapping rays the variable is depth. Lateral coordinates and normal codes on the front stay fixed. The fit balances matching measured directions with the derivatives of the actual range field. A detected depth discontinuity keeps separate layers. Front visibility is checked on the actual added triangles and at native and half-pixel spacing. The thin support ring is already in the first stamp and is included in outside counts.

Some sheets cut off the subject on a straight row. Forcing two camera cuts to be one physical contour can bend the range field at the end of the image. A second calibration is tested with five groups of spatially separated patches. The script keeps it only if the held-out error decreases and the original anchor error does not increase. The [Arun](transfer/arun/sight1-camera.json) and [Orla](transfer/orla/sight1-camera.json) records include rejected trials. The raw comparison image, mask and measured values never move. A projection past the last measured row is counted in full and reported as a subset of the excess.

The third step registers a single camera against shared geometry. It searches along incoming rays for depth allowed by **both** earlier views, then tests triangles before accepting them. The third export retains the old vertices, triangle indices and normal bytes. A raster check compares the actual earlier visible triangles and depths through both earlier cameras at two sampling densities. A veto leaves an uncovered pixel. The script never paints a failed region with the source image.

### Replay the early layers

From the repository root with this project's capture cache, use unused tags to preserve earlier results. Both programs double-check the method fingerprint and the original sheet. The commands below generate files locally. Add `--live` to **both** reconstruction commands when a verified sequence should become current in the private viewer.

```sh
export THRUM_OFFLINE=1
for person in arun orla
do
  .venv/bin/python proof/80-surface/study.py "$person" --seed 137 --variant clean --check-source
  .venv/bin/python proof/80-surface/study.py "$person" --seed 137 --variant clean --tag replay-pair
  .venv/bin/python proof/80-surface/study.py "$person" --seed 137 --variant clean --add-crown-to replay-pair --tag replay-top
done
```

[Export comparison script](compare_exports.py) checks the source, pose, parent and mesh hashes. It renders two existing meshes through each recovered camera without refitting. Each matrix row holds an export fixed and each column holds a camera fixed. Windows are diagnostic coordinates on the original sensor. The solver receives none of these coordinates.

```sh
.venv/bin/python proof/80-surface/compare_exports.py arun layers2 sight1 --seed 137 --window 1661 1087 48 48 --window 1787 1364 48 48 --window 1520 1070 440 440 --out .cache/surface80/arun-check.json
.venv/bin/python proof/80-surface/compare_exports.py orla layers2 sight1 --seed 137 --window 1786 1143 48 48 --window 1560 1040 440 440 --out .cache/surface80/orla-check.json
```

