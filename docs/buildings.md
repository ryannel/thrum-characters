# Procedural buildings

For multi-storey shop houses, measured façades, editable streets and streaming, see [Shop houses and streets](streets.md).

The hall workflow builds single-storey rectangular halls. It supports red brick with arched iron windows and a slate roof, or painted timber with rectangular windows and a standing-seam roof. Both have a double entrance, an accessible room, a deck, trusses, a workbench and optional studio furnishings. The brick kit includes a stove, chimney and rainwater pipes.

## Build a public example

Use the repository Python environment and local npm dependencies. No generated reference, API key, server or add-on is needed.

```sh
export THRUM_OFFLINE=1
.venv/bin/python thrum.py building examples/buildings/kiln.json workspace/kiln --lod --check --viewer
.venv/bin/python thrum.py building examples/buildings/loft.json workspace/loft --lod --check --viewer
```

Open `inspect.html` locally. Drag to orbit and scroll to zoom. Select Section for the cutaway. The doors and sun have independent sliders. The compiled GLB is embedded, so rebuild the HTML after changing the model. The cutaway hides the roof, trusses and rafters for inspection.

| File | Purpose |
| --- | --- |
| `master.blend` | Metre-scale Blender project with packed textures, named assemblies, editable profiles and live edge bevels |
| `building.glb` | Portable Y-up geometry, tiled base colour and normal maps, scalar roughness and metallic factors, transparent glass, separate door pivots |
| `building.json` | Design and digest, part names, door limits, approach points and suggested collider sources. Coordinates use Blender Z-up metres. Convert vectors with (x, z, −y) |
| `lod1/` | Optional lower-detail package retaining the same openings and hinge controls, omitting bevels and small furnishings |
| `audit.json` | Reloaded aperture, passage, downpipe and moving-door checks with `--check` |
| `locks.json`, `locks.png` | Sampled depth comparisons for the two runtime levels with `--lod --check` |

Use a new output directory for each design revision. Regenerating replaces the generated files, including the master. An edited master is independent of the recipe. Automatic merging of Blender edits into a future build is outside this prototype. Collision entries describe how an engine could construct colliders. There is no physics solver or baked navigation graph here.

## Author a design

All measurements are in metres. The origin is at the centre of the foundation at grade. The front faces negative Y. Each wall has its own horizontal coordinate running left to right **as seen from outside**. Zero is the wall centre. A negative coordinate on the right wall is toward the entrance. The four keys are `front`, `right`, `rear` and `left`. Use an empty array for a blank wall.

* `width` spans the gable, `depth` spans each long wall, `eaves` starts at grade and `rise` is the additional height to the ridge.
* `style` accepts `brick` (default) or `timber`. Set `furnished` to false to omit the loose studio fit-out. The bench remains.
* An opening has `kind`, `center`, `width`, `sill` above grade and total `height` including the curved head. Use one front `door`, any number of `window` entries and optionally a brick `round` oculus. The door sill sets finished floor height.
* The dimensions and spacing checks in [design.py](../thrum_pipeline/buildings/design.py) describe the kit's supported range. They are game-asset constraints. Check the actual result even for an accepted recipe.

## From reference to recipe

The optional [capture stage](../thrum_pipeline/buildings/capture.py) uses the shared Nano Banana client. Its three research briefs are in the script. It checks prompt, input digests and cached output before reuse. Only an explicit `--online` on this separate command with offline mode disabled can fill a missing paid capture. Concept and elevation generation are independent of all later builds.

```sh
# Replay previously cached observations
THRUM_OFFLINE=1 .venv/bin/python -m thrum_pipeline.buildings.capture workspace/buildings/references concept elevations inside
# Or start here with an authorised local elevation sheet
.venv/bin/python -m thrum_pipeline.buildings.survey workspace/buildings/references/elevations.png workspace/study --width 7 --depth 11 --eaves 4 --rise 2
.venv/bin/python thrum.py building workspace/study/design.json workspace/study --lod --check --viewer
.venv/bin/python -m thrum_pipeline.buildings.reproject workspace/study workspace/buildings/references/elevations.png
```

The expected sheet is a white 2×2 orthographic grid, front and right above rear and left. The survey uses colour contrast, component shape and physical size to propose dark openings on warm siding. For timber add `--style timber`. Check the green rectangles on `survey.png` before using the proposal. Missing openings, an incorrect view order, mirrored sides and lighting drift remain possible. Each panel has its own scale based on the supplied wall span. The drawing does not determine the absolute scale.

The recipe takes dimensions, counts and offsets from the survey. Wall thickness, arch type, pane division, joinery, structure, materials and interior layout are rules or inputs. The interior concept informed the kit. No generated pixels are projected onto the mesh. `reproject` measures the reloaded wall holes against local dark regions of the fitted sheet. It cannot detect an omitted opening outside the measured boxes.

## Test a conflicting street view

The original character method commits first-hit observations in successive cameras. Architecture needs explicit visibility layers. A ray through a window can hit the glazing, a mullion, or the far side of the building. Here the opening polygon is shared by the wall cut and pane. The lower-detail check compares float32 wall and glass depths, including misses, over eight rising views. It reports full-scene changes separately. In the diagnostic, cyan marks glazing, orange a changed full-scene hit, and red a protected-layer change. The samples do not certify continuous visibility, material equality or an invisible LOD transition.

For a three-quarter view from the front right, supply an anchor JSON with the image `width` in annotation pixels, seven `corners` and evaluation data as below. Each point is [u, v] from upper left. Mark the front left, front right and rear right corners at grade, then the same three at the eaves, then the front roof peak. Supply `centers` for evaluation in front-then-right recipe order. Only the corners fit the camera. The two example studies used hand-marked points on 1000-pixel-wide previews.

```sh
d=workspace/buildings/tide
art=workspace/buildings/references/concept.png
.venv/bin/python -m thrum_pipeline.buildings.perspective "$d" "$art" "$d/anchors.json"
.venv/bin/python -m thrum_pipeline.buildings.bays "$d" "$art" "$d/anchors.json"
.venv/bin/python thrum.py building "$d/proposed-design.json" "$d/constrained" --check --viewer
.venv/bin/python -m thrum_pipeline.buildings.front_lock "$d" "$d/constrained"
```

The optional second pass rectifies the side wall at half the glazing recess. It searches for a common translation of all right-hand windows against low-chroma dark pixels, preserving spacing. The brick pass limits movement to clear the downpipes. `bays.json` records the raw match and proposed motion. Treat a rejection or failed front lock as a conflict. Keep the approved design separate. This workflow does not select which source is authoritative. The front lock compares geometric first depths, including glass, across both reloaded packages at 80 samples per metre. It does not lock reflections, transmitted colour or the view through the glass.

## Inspect offline

```sh
.venv/bin/python -m thrum_pipeline.buildings.review workspace/kiln street rear entry window inside cut roof loft desk --width 1280 --samples 16
.venv/bin/python -m thrum_pipeline.buildings.film workspace/kiln
node thrum_pipeline/verify/gltf_inspect.mjs workspace/kiln/building.glb
THRUM_OFFLINE=1 .venv/bin/python -m unittest tests/test_buildings.py
```

The optional film requires ffmpeg with libx264. Its three shots render real geometry from the imported GLB. The frames are cached by GLB digest and render settings. For changed camera code use a fresh frame directory. The reviewer changes exposure indoors. The viewer uses different lighting and rasterised shadows.

The geometry audit samples each opening on a 35 mm grid and tests a 1 m by 2.1 m passage with the door fully open. It compares moving triangles against stationary parts and the other leaf at 91 synchronous positions. The radius calculation accounts for the back corner of each slab. Hardware, hinges and other contacts still require the mesh checks. These are discrete game-asset tests, not a continuous collision proof.

## Scope and provenance

The two JSON recipes under `examples/buildings` are original procedural examples. The generated images, receipts, annotations, review assets and their derived design studies remain under ignored `workspace/`. The standalone viewer includes the Three.js licence. Keep the provider studies private pending the separate [provenance](provenance.md) and [provider](provider-terms.md) review. This branch does not assert release rights for provider output.

The method currently assumes one rectangular room. Multi-storey circulation, interior partitions, irregular footprints, full material calibration, per-source style recovery, destructible geometry and engine-specific packaging remain open.

## First experiment, 27 December 2026

Six cached Nano Banana images covered two development subjects and one blind sheet. The first two studies had concept art and orthographic sheets. Only the pump house had an interior image. Where that image omitted openings visible in the elevations, the measurements won. Additional examples used only locally authored JSON.

| Study | Openings | Near triangles | LOD 1 triangles | Aperture probes per level | Mean fitted opening IoU |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tidal pump house | 14 | 109,430 | 30,318 | 27,885 | 97.1% |
| Timber workshop | 16 | 88,074 | 15,674 | 36,292 | 99.4% |
| Exchange, corrected | 11 | 86,898 | 24,370 | 22,265 | 98.7% |
| Kiln example | 7 | 78,191 | 20,947 | 21,727 | — |
| Loft example | 8 | 34,062 | 10,558 | 30,380 | — |

The five two-level compiles took 2.7–5.8 seconds each in local runs. Timing starts inside the Python compiler and includes Blender startup, maps and export. It excludes concept capture, inspection, the viewer build and all rendering. These are individual runs under varying machine load. The ten GLBs passed Khronos validation without errors or warnings and loaded in Blender, Three.js and headless Godot. This does not establish renderer parity.

The original blind exchange detected the intended openings but failed the motion test. Its door leaves collided at 6° and 7° in the detailed mesh and 5° through 8° at LOD 1. The revision limits the hinge-to-back-corner radius and passed on both meshes. This is a regression retest. Another untouched subject is needed to claim transfer of the revised motion method.

Across eight cameras at 384 × 192, the sampled wall and pane first depths were bit-identical between levels. Whole-scene silhouettes changed at 29 samples for the pump house and 10 for the workshop. An alternative street fit for the pump house initially intersected the downpipe. Constraining the translation to 25 cm toward the front and 14 cm down kept the revised fit clear. All 408,000 front samples matched. The timber alternative changed 312 of 504,640 front samples where trim projected past the wall, so the elevation build remains the default. These are geometric comparisons under particular cameras. The street concepts and elevations disagree and neither was signed off as a final design.
