# Building assets · resume here

Paused 27 December 2026. **Working candidate, design fidelity still open.** The goal is a repeatable path from one concept to an editable master, portable models and a playable Thrum package. The agent chooses what needs evidence and judges the result. Scripts own the repeatable work. The current supported family is attached English shop houses with two or three bays and three or four storeys. Keep the people pipeline independent.

Read [vision](../vision.md), [building creation](../.agents/skills/thrum-building-build/SKILL.md) and [building review](../.agents/skills/thrum-building-review/SKILL.md). The latest entry point is [thrum.py](../thrum.py) `asset`. The earlier [building](buildings.md), [street](streets.md), [street photography](street-photos.md), [transfer studies](street-studies.md) and [quarter](quarters.md) tools remain available for other scales.

## First five minutes

From the repository root on the original Mac, inspect these paths first. Everything below `workspace/` is local, private and ignored by Git. Never regenerate missing paid observations during replay.

```sh
export THRUM_OFFLINE=1
py=.venv/bin/python
base=workspace/city/production
job=$base/reed
brief=examples/assets/reed.json
build=$job/builds/341bc31285c99f97b4dd
sdk=$PWD/$base/rust/target/debug

cat "$job/asset.json"
$py thrum.py asset plan "$brief" "$job"
$py thrum.py asset plan examples/assets/loom.json "$base/loom"
cat "$build/checks/verification.json"
cat "$base/loom/fit-first.json"
```

Both plans should show zero missing images on this machine. The pinned build above is the first verified candidate. Use `asset.json` to find the newest revision after subsequent builds. Open `$build/visit/walk/walk.html` directly. Use WASD, drag to look and try the guided stops. The field guide for earlier studies is `workspace/city/index.html` and the larger two-row browser walk is `workspace/city/walk/lanes/walk.html`.

| Local evidence | What to inspect |
| --- | --- |
| `reed/refs/{concept,front,room,bindings,textile}.png` | Design, frontal survey, intended shop, reusable surface studies |
| `reed/fit/openings.png` and `loom/fit/openings.png` | Yellow observed rectangles, cyan constructed rectangles, red unseen defaults |
| `reed/compare1/{glass,books,checkout,shelves,home,sofa}.png` | Cycles renders from the detailed study. Compare against `compare0` |
| `$build/visit/walk/proofgame1/{street,glass,shop,living,streetagain}.png` | Browser views of the packaged building |
| `game/drive5/{closed,moving,open,room}.png` and `travel.json` | Actual native offscreen game and movement log |
| `loom/fit-first.json` and `loom-freeze.txt` | First untouched transfer result and hashes of the frozen solver |
| `reed/refs/reverse.png` and `loom/refs/reverse.png` | Held-out obliques. Reserve for evaluation, exclude from fitting |

Paths in the table without a shell variable are relative to `workspace/city/production/`. A clean checkout contains scripts, briefs and skills. For a no-credential example without these private caches use the [street quick start](streets.md#try-it-locally). To reproduce the exact design elsewhere, restore the authorized reference and receipt folders together from private storage.

## What was proven

**Rook & Reed** is the three-storey walkable development example. Six Nano Banana images took about 160 seconds total. With those images, a prepared material library and cached depth, the first build including the viewer, reload checks and local cook took 40.55 seconds on this Mac. Treat that as one measurement. It excludes SDK installation, capture, material preparation and subsequent review.

- The front gave six of six upper frames, two-by-two sash divisions and a 1.011 vertical scale. The solver used a 7.45 m frontage supplied by the brief. The construction includes a rear wing, two staircase transitions, 15 rooms, 14 hinged leaves and 28 lights.
- The portable GLBs have 461,121 triangles furnished, 17,699 exterior and 102 distant. Both Blender masters reopened. Khronos and Three.js checks and Godot 4.8 imports passed for all three models. Seven registered comparisons found unchanged front and glass geometry when switching the exterior to the furnished asset.
- `checks/access.json` records 91 poses per hinge sweep and a minimum 2.4245 m stair headroom. The route checker recorded 23 routes and 4,674 samples with no reported errors. Browser captures cover selected stops only.
- The level adapter split moving leaves from stationary solids. Read `package/thrum/scene.json` for coordinates, pivots, room marks and matching leaf models. The reconstructed shut pose passed across 700,614 vertices. The cooker reported 434 products. A repeated cook returned `published: null` with the same active store. Verification now checks the active publication on both paths.
- Native Thrum on Metal reached the shop after E. The closed-door control stopped 0.30 m short of the hinge plane. After rewind, the leaf reached 0.53 and then 1.0 open and the player travelled 1.95 m beyond the plane. The prototype was run on the preceding `reed/game3` export. Compared with the pinned package, its static level has identical positions, indices, normals, textures and JSON. Two UV buffers and seven tangent buffers differ slightly, by at most 0.000001 and 0.000101 respectively. Leaf files match. Repeat native play on the exact promoted build before sign-off. The browser and native tests are distinct.

**Ivy Loom** is the four-storey, two-bay street-only transfer case. Three images are cached. The frozen method detected all six frames and the three-by-four bars. Enforcing the minimum floor spacing displaced the top pair by 0.57 and 0.58 m. Both show up in `review`. The first fit is saved. The full street-only package and reverse-view review were pending at pause.

## What drives the asset

- [Brief](../thrum_pipeline/asset/brief.py) and [capture](../thrum_pipeline/asset/capture.py) define a view dependency graph. A street job requests concept, isolated front and opposite oblique. Walk adds the shop interior. Optional close studies add one shelf and one textile for Reed. These counts describe the current recipe. Ten views per building have no established justification.
- [Measurement](../thrum_pipeline/asset/measure.py) and [fitting](../thrum_pipeline/asset/fit.py) convert rectified frame evidence to metric openings. The brief supplies scale, trade, style family, sign, bay count and floor count. The procedural kit infers depth, plan, rooms, stairs, roof pitch, shopfront and furniture. The room reference guides the material studies. Direct recovery of that room's layout remains open.
- [Panels](../thrum_pipeline/asset/panels.py) split the shelf into 13 bindings. Shape rules supply curved spines, cover boards, pages and sewn cushions. Image detail feeds colour, roughness and normal maps. A checked relative inverse-depth estimate can contribute limited relief. A single picture cannot establish hidden geometry or calibrated material response. Review repeated stock, baked lighting, grain and cloth at close range.
- [Construction](../thrum_pipeline/buildings/city/), [packaging](../thrum_pipeline/asset/workflow.py), [engine conversion](../thrum_pipeline/asset/engine.py) and [game templates](../thrum_pipeline/asset/game.py) run locally. The architectural method measures planar openings and uses construction rules. Ray comparisons protect finished surfaces across tiers. The human spiral reconstruction solver does not generate these buildings.
- Generated art and the resulting packages remain candidates for private review. Keep any source licences and receipts. Check [provenance](provenance.md) and [provider terms](provider-terms.md) before redistribution. The Thrum copy uses alpha-tested glazing. The portable copy retains blended glass. Native reflections and lighting differ.

## Resume in this order

1. Preserve `loom/fit-first.json` and `loom-freeze.txt`. Run the existing street-only build below before changing the solver. Review both untouched reverse views independently. Record differences in openings, fascia, storey spacing and pane divisions. Keep generated-view inconsistency separate from errors in the fit.
2. On development examples, solve the vertical scale and floor constraints across all rows together. Keep the measured boxes and the adjustments visible. Check stair and doorway clearance on every revision. Evaluate the revised method on another unseen design. Loom becomes development evidence once used for tuning.
3. Improve design fidelity before increasing city size. Reed needs broad display panes, a linen shade, darker low-gloss joinery and less saturated masonry. The shop needs a clearer aisle, a busier counter and less repeated stock. Derive controls from measurable evidence or explicit design choices shared across the kit. Compare the same camera and light before and after each change.
4. Promote the local door probe `$base/cross.py` to a tested SDK regression. Match the forward durations exactly, assert window collision and trace both stair turns. Save the hash of the level actually played. Check for UV and tangent export variability. Add asset-level unit coverage for cache invalidation, no-spend replay, fitting and warm cooks. Keep design approval and release rights explicit.

## Commands for replay or a new job

Use the project Python environment, Blender Python, installed npm dependencies and Godot 4.8 (`GODOT_BIN` or the repository cache) for full checks. The SDK and cooker are optional for the portable path. The local SDK checkout at `$base/live` is [Thrum 66fee2a](https://github.com/thrum-engine/thrum/tree/66fee2acc779464ce4370b3c2a6d447f07221a17). The binaries live in `$sdk`.

```sh
# Continue the frozen test on this machine
shasum -a 256 -c "$base/loom-freeze.txt"
$py thrum.py asset build examples/assets/loom.json "$base/loom" \
  --viewer --cooker "$sdk/thrum-cook"

# Recheck the existing Reed package without building another revision
$py thrum.py asset verify "$brief" "$job" --cooker "$sdk/thrum-cook"

# Rebuild from cached observations when deliberately starting a new revision
$py thrum.py asset fit "$brief" "$job"
$py thrum.py asset build "$brief" "$job" --viewer \
  --materials workspace/city/rooms/pbr-b \
  --bindings-depth "$job/refs/depth-0663279b2552d2ba/relative.npy" \
  --cooker "$sdk/thrum-cook"

# Native SDK example using the isolated cache on this Mac
(
depot=$PWD/$base/rust
export RUSTUP_HOME="$depot/rustup" CARGO_HOME="$depot/cargo"
export CARGO_TARGET_DIR="$depot/target" PATH="$depot/cargo/bin:$depot/bin:$PATH"
export RUSTUP_TOOLCHAIN=1.100.1 CARGO_NET_OFFLINE=true HOME="$depot"
export CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=5
export SDKROOT=$(xcrun --show-sdk-path)
export CXXFLAGS="-isysroot $SDKROOT -isystem $SDKROOT/usr/include/c++/v1"
export BINDGEN_EXTRA_CLANG_ARGS="$CXXFLAGS"
$py thrum.py asset game "$brief" "$job" --sdk "$sdk/thrum" \
  --output "$base/reed-native-next"
)

# Local regression suite
$py -m unittest tests/test_buildings.py tests/test_city*.py tests/test_quarter.py
```

The focused suite passed 61 tests at the pause. The pinned package was separately verified. A new code signature can create a new build folder. Protect existing outputs and artist edits. Use the same `--corrections FILE` with fit and build for a reviewed revision. A corrections file must include the exact `source` SHA-256 of `front.png` and a `reason`. Each entry under `openings` uses one-based `row` from the bottom, one-based `column` from the left and `pixels` as top-left x, y, width, height.

For a new design copy a brief, change the ID, supply a fresh job directory and run `asset plan`. Import approved images with `asset capture BRIEF JOB --local DIR`, named by view, or use `--only concept` to start. Only an authorized online capture should set `THRUM_OFFLINE=0` and pass `--online --limit N`. This sends required parent images to the provider. Check partial receipts before any retry. The build, fit and verify commands consume the cache offline.

For the optional measured material library run `.venv/bin/python -m thrum_pipeline.buildings.city.detail.library workspace/city/materials NEW_DIRECTORY` against the pinned source cache. An explicit `--fetch` with network access and `THRUM_OFFLINE=0` is needed only for uncached originals. The bindings depth flag can be omitted. Library preparation and image capture have separate receipts.
