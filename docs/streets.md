# Shop houses and streets

[Buildings](buildings.md) also has a street workflow. Start with an elevation for a whole row. Divide the frontage into stable addresses, build exterior lots and reserve working interiors for places the player can enter. The same outlines, windows, signs and entrances feed both versions. All compilation, repair, validation, packing and viewing work offline. Concept generation is a separate optional step.

## Try it locally

Run from the repository root with the project's Python environment, Blender Python wheel and local npm dependencies installed. These original examples require no private inputs or API keys.

```sh
export THRUM_OFFLINE=1
py=.venv/bin/python
ex=examples/buildings
$py thrum.py street $ex/terrace-four/layout.json $ex/terrace-four/style.json \
  workspace/shop-house --full M03 --tiers --check --viewer
$py thrum.py district workspace/mixed --frontages $ex/frontages.json \
  --enter N02/M03 --check --viewer
```

Open `workspace/shop-house/inspect.html` for the individual house, or `workspace/mixed/shared/inspect.html` for the street. Drag to orbit. Choose a shop on the plan or use **Enter a shop** to walk upstairs, inspect each floor and switch to a cutaway. The district example includes two different block lengths, half-timbered gables, shop houses and labelled addresses on both sides. Use [the other terrace](../examples/buildings/terrace/layout.json) and its matching style to test a three-storey version.

For an exterior-only street and one subsequent edit, run the following in fresh directories.

```sh
$py thrum.py district workspace/market --market --viewer
$py thrum.py district workspace/barbers --edit-from workspace/market \
  --patch $ex/replace-shop.json --enter N03/M03 S03/M03 --viewer
```

The [sample patch](../examples/buildings/replace-shop.json) matches the default five paired blocks with seed 0 and market dressing. It replaces a single shop at N03/M04. The optional visits load two separate bookshops. Omit `--enter` to ship only exteriors. Use `--check` to reload cells and check their openings, depth and imports. The package builder also checks the removable shell and the full house when preparing a visit.

### Fit an elevation and turn a house into a shop

The [Ashwick example](../examples/buildings/ashwick/rules.json) starts with one original render of five houses, a scale, four party walls and upper window counts. Run either or both commands in order. The second keeps the first set of measured openings and creates a separate commercial interpretation with an enterable four-storey bakery.

```sh
$py thrum.py frontage $ex/ashwick/rules.json workspace/ashwick \
  --desk --build --tiers --check --viewer
$py thrum.py frontage $ex/ashwick/rules.json workspace/ashwick \
  --shops 75 --build --full H04 --tiers --check --viewer
```

Open `workspace/ashwick/proposed/desk/index.html` to inspect the fit. Compare `proposed/street/inspect.html` with `proposed/shops-75/street/inspect.html#H04`. Read [how to fit a street photograph](street-photos.md) for the controls, editor, measurements, limits and optional detector route.

### Open several businesses on the same row

The [seven-shop example](../examples/buildings/seven-shops/style.json) has a bakery, greengrocer, tea room, bookshop, general store, barber and draper. All seven have three or four storeys. Use a fresh directory for each example.

```sh
seven=$ex/seven-shops
$py thrum.py street $seven/layout.json $seven/style.json workspace/seven \
  --full M01 M02 M03 M04 M05 M06 M07 --tiers --check --viewer
$py thrum.py district workspace/two-sides --frontages $seven/frontages.json \
  --enter N01/M01 N01/M02 N01/M03 N01/M04 N01/M05 N01/M06 N01/M07 S01/M03 \
  --check --viewer
```

The first build puts all seven furnished houses into one GLB. Pick a house and room, try the hinge slider, then use **Walk upstairs** or **Floor**. The second keeps the two street sides batched and streams one selected interior into place. It includes a further bookshop on the opposite side to test the rotated approach. The district viewer accepts a local address fragment such as `#N01/M06`. In the single-row viewer use `#M06`.

For the street-only version, omit `--enter`. Each shell has a fitted window bay, roof and independent editable source. The projection used on distant buildings is generated from the exported colours. It contains no photograph. You can later enable visits in another package without repeating the exterior build.

```sh
city=thrum_pipeline.buildings.city
$py -m $city.stream workspace/two-sides workspace/two-sides/tea \
  --enter N01/M03 --viewer
```

Publishing refreshes the district's local `addresses.json` for the **new** selection. Each viewer package retains its own `world.json`. Keep the authoring directory for the original recipes, masters and checked geometry. The standalone viewer embeds all data, so use the HTTP version to measure network demand.

## Contract for an agent

1. **Allocate the ground.** Use `district --blocks 5 --seed 0 --market` for a variation study. For measured sites provide a [frontages file](../examples/buildings/frontages.json). Each block has a north and south row with matching total widths. One measured side can set the width of the generated side. Use `length` in metres if both sides are generated. Each pair spans 14–72 m in this prototype. The road is straight and level with 22 m between front walls and 13 m reserved at intersections.
2. **Specify a row.** An imported side uses `layout` and `style` paths relative to the frontages file. A generated side uses an integer `seed` and `count` of 2–10 shops averaging 6.85–8.40 m. Optional `market_seed` adds pavement details and trees. A generated side receives themed shop fittings as well. Choose `accept_draft: true` only after deciding a proposal with uncertain openings is usable. Unresolved missing lots and mismatched widths stop the build. The compiler allows 2 mm of rounding error.
3. **Keep measurements and art direction separate.** A terrace layout lists ordered lots with `id`, `width` and `floors`. Each upper floor contains windows as `[local centre X, sill Z above grade, width, height]` in metres. The matching style sets trade, sign, paint, finish, depth, return, dormers and which exposed ends receive corner shops. See [the planner](../thrum_pipeline/buildings/city/plan.py) and [the timber kit](../thrum_pipeline/buildings/city/timber.py) for limits. The entrance, rear return, furniture and unseen elevations are authored kit choices unless separately supported by evidence.
4. **Edit by address.** Read `inventory.json`. Copy its `base` digest and submit a list of changes with `address` and `set`. The allowed fields are label, paint, finish, shop, extras and dormers, subject to kit validation. Revision, type, address and incompatible attachment checks run before a new edition is written. Package hashes then check that no other lot moved or changed. Unchanged rows may reference the earlier edition by relative path. Keep that directory and the lot cache together with the recipes.
5. **Decide which places open.** Use `--full M03 M04` on a row or `--enter N01/M03 N01/M04` on a district. Furnished terraces need plain party walls, an unobstructed shop entrance, at least 6.7 m of frontage and two or three residential floors. The bookshop has separate public and residential entrances. The other trades use an internal stair lobby reached through the shop. The barber's deeper displays call for a side entrance to that lobby. For another building family, exterior-only output is the current limit.
6. **Inspect changes.** Compare near, distant and cutaway views in the viewer, then reload the GLB in the target engine. Generated masters live in the cache. Use `street.json` to locate the exact per-lot path. Preserve hand-edited masters outside the cache or choose a fresh cache before rebuilding.

### Find a front door or a room

The local `addresses.json` maps each stable address to its footprint, rotation, support from reference images, and relative file paths and hashes for the master, baseline GLB and manifest. Look up `lots["N02/M03"]` in the mixed example. Only lots with `enterable: true` have a furnished interior and room targets. A shop or home approach alone indicates a door on the street. The browser package omits private master paths.

`--check` or publishing a viewer produces `pavement.json` and `pavement.png`. To regenerate the check and query an approach between the timber row and the bookshop's private entrance, run the following.

```sh
$py -m thrum_pipeline.buildings.city.walkways workspace/mixed workspace/mixed/pavement.json \
  --route N01/T01.shop N02/M03.home
$py -m thrum_pipeline.buildings.city.addresses workspace/mixed --enter N02/M03
```

The first command projects exported geometry at 32 pixels per metre. It checks continuous ground support and clearance along fixed pavement strips, crossings and door approaches for a 28 cm radius, 1.94 m high body with a kerb step. It returns the shortest horizontal path in this graph. The second verifies asset hashes and refreshes the local index. Repeat the original list of visits when indexing. Ground height, live obstruction avoidance, traffic and collision response remain engine responsibilities.

### What changes when someone goes inside?

The [range check](../thrum_pipeline/buildings/city/ranges.py) reads the original named meshes and the material-batched GLB. It compares retained vertex attributes for every triangle and records the contiguous range of indices each lot owns in each material. The [browser](../thrum_pipeline/buildings/city/mask-slot.mjs) validates the ranges before changing draw groups. It skips those intervals, displays the furnished house at the recorded offset, and restores the original material and draw groups on exit. The original index and vertex buffers stay intact. The technique assumes the compiler's ordered batches. Reordering triangles in an external optimiser invalidates the range table.

The interior contains its own copy of the exterior and doors. Seven rising views compare front glass, wall faces and protected scene depths across the swap. Each audit also checks the actual door pivots at 91 angles, floor connections, stair clearance and 1,001 points along the same route as the viewer. The route assumes open doors. A game needs to control them.

## How many images?

A useful first pass is one clear, nearly square elevation across several shops with scale and boundaries. Where there are trees or strong perspective, start with two overlapping views taken from opposite halves of the frontage. Record at least one measured length, the lot divisions and a height reference. Mark four or more well-spread points on each wall plane. Photograph each exposed corner separately. Add views aimed at the remaining masked areas, ideally from the opposite side of the obstruction. Capture plans, floor heights and separate interior views when replicating the real building. Exterior evidence alone leaves many possible stair and room layouts.

See [panorama fitting and multi-view checks](street-photos.md) for a longer run of houses. Use original or licensed inputs. Keep private captures, annotations, generated observations, model weights and derived study assets in ignored storage. The existing [provenance](provenance.md) and [provider notes](provider-terms.md) apply. The branch does not download street imagery. Do not treat a generated alternate view as a calibrated photograph of the first design.

### From an elevation

```sh
city=thrum_pipeline.buildings.city
$py -m $city.evidence workspace/source/row.png workspace/survey --length 42 --count 6
$py thrum.py street workspace/survey/proposed.json workspace/source/style.json \
  workspace/first-pass --tiers --check --viewer
```

Use a clear square-on elevation with a plain margin for this detector. Compare `survey.png`, `measurements.json` and `residuals.json`. The glass and frame detectors fail differently. The fit regularises repeated window positions and reports large changes. [amend.py](../thrum_pipeline/buildings/city/amend.py) can apply explicit, source-hash-checked corrections before fitting. [timber_survey.py](../thrum_pipeline/buildings/city/timber_survey.py) is a separate contrast-based experiment for half-timbered façades, with a ground and fascia point at every lot boundary.

To replay an already cached concept and perspective, run `$py -m $city.capture workspace/concepts row street`. Filling missing images requires a separate explicit `--online` capture with offline mode disabled. The paid step uses the project's Nano Banana client. No build or test needs it. Shipped surface maps and signage are procedurally authored.

### From calibrated photographs

Use an input like this for a single wall plane. Set the coordinates and measurements to the actual scene. Each control is `[pixel u, pixel v, metres X, metres Z]` with the image origin at top left and the wall origin at the left end of the ground line. Provide optional SHA-256 digests, exclusion polygons in the same pixels, and `annotated_width` for marks made on a resized copy. `position` is the camera's XYZ in metres, with Y negative in the street. It is needed for scouting retakes.

```json
{
  "length": 14, "height": 14, "band": 4.1, "ppm": 50,
  "cuts_m": [0, 7, 14], "count": 2,
  "views": [
    {
      "file": "front.png", "position": [7, -16, 1.7],
      "pairs": [[20,720,0,0], [720,720,14,0], [720,20,14,14], [20,20,0,14]],
      "exclude": [[[114,275], [193,275], [193,621], [114,621]]]
    },
    {"file": "retake.png"}
  ]
}
```

```sh
$py -m $city.scout workspace/source/calibration.json workspace/next.json --ids 1 --budget 2
$py -m $city.align workspace/source/calibration.json workspace/aligned
$py -m $city.observe workspace/aligned/calibration.json workspace/proposal
```

If all views have controls, run `observe` directly on the original calibration. The optional aligner estimates unmarked shots against fixed anchors with multiscale SIFT, robust planar fitting and local optical flow. Rejected views are listed in `alignment.json` and left out of the new calibration. Check the preview and control residuals. Repeating bays, projecting cornices, reflections and parallax can move even accepted matches. The scout approximates occluders at a configurable distance from the façade. It suggests viewpoints, without checking physical access to those positions.

Inspect `rectified.png`, `coverage.png`, `survey.png`, `observations.json` and `proposal.json`. Each opening preserves raw support, fitted geometry and an observed, review or inferred state. Keep the distinction when approving the row. This is a geometric prior for regular shop houses. Curved blocks, arbitrary glazing, different planes, non-repeating balconies and full scene reconstruction need more work.

## Runtime and evidence

| Output | Use |
| --- | --- |
| Per-lot `master.blend`, `building.glb`, `building.json` | Editable mesh groups, real openings, physical units, material maps, building recipe and available room, light, hinge and stair records |
| `street.glb` and `street.json` | Detailed unbatched row with local identities and cache paths. `--full --tiers` writes static shell tiers under `exteriors/` |
| `block.glb` | Same exterior triangles batched by material. Glass stays separable for sorting |
| `far.glb` | One opaque material per row, simplified roofs, chimneys, window ledges and market details. The character rasterizer projects unlit material colour and glazing from the geometry. This tier loses depth up close |
| `district.glb`, `skyline.glb` | Single-file mixed-detail and distant assemblies with junctions |
| `inventory.json`, `addresses.json`, `pavement.json` | Revision for edits, local source and room lookup, and checked horizontal approach routes |
| `shared/world.json`, content-addressed glTF resources | Reusable buffers, textures, transforms, addresses, build hashes and optional replacement interiors. Keep the complete shared directory and its credits |
| `shared/index.html`, `shared/inspect.html` | Serve the first over local HTTP for demand loading. Open the second directly for an offline review with all resources embedded |
| `checks/`, `visits/` | Depth comparisons, aperture probes, import checks and any promoted lot audits. The visit house files also include a walkability diagram |

The browser displays one detailed pair at a time, retaining the distant street elsewhere. A visit replaces one shell. In Blender coordinates X runs along the row, Y points away from the street and Z points up. For glTF use `(x,z,-y)`. Opposite rows rotate half a turn around Y before translation. Collision, navigation, streaming and gameplay solvers belong to the engine. A point on a room plan or a sampled door sweep does not certify accessibility or building safety.

For square blocks, rear faces, gardens and edition patches see [districts and city blocks](quarters.md).

Use the [experiments and measured limits](street-studies.md) to decide where to spend capture and review time.
