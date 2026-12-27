# From a street to city blocks

Start with [shop houses and street files](streets.md). A district is a sequence of facing rows. A quarter places checked 42 m terrace rows on four sides of a square block. It uses 20 m corner returns, 22 m streets and a separate junction kit. That constraint gives a simple guarantee for the layout stage. It also excludes arbitrary street networks, irregular intersections and sloping terrain.

## Two useful builds

Run offline at the repository root. Start in new output directories. The six-shop rows built by `--market` have the exposed corner needed for a closed block. The input district must include a current pavement graph. Include `--check` when creating it.

```sh
export THRUM_OFFLINE=1
py=.venv/bin/python
city=thrum_pipeline.buildings.city
$py thrum.py district workspace/market --market --check
$py thrum.py quarter workspace/large workspace/market --size 7 --near 4 --check --viewer
```

This larger example places 1,176 addresses using 60 source buildings. Every placement has an identity, outline, approach and transform. An agent can replace one occurrence while the other instances still refer to the original row. Repetition is visible. The example measures the use of shared assets.

For greater variety, add two original row libraries and give every block a courtyard. This version uses 36 source rows once each.

```sh
$py thrum.py district workspace/shops --edit-from workspace/market \\
  --patch examples/buildings/replace-shop.json --check
$py -m $city.neighbours workspace/menu
$py thrum.py district workspace/quay --frontages workspace/menu/quay.json --check
$py thrum.py district workspace/gardens --frontages workspace/menu/gardens.json --check
$py thrum.py quarter workspace/ward workspace/shops workspace/quay workspace/gardens \\
  --near 8 --courts --check --viewer
```

Open `shared/inspect.html` to orbit, move between junctions, select an address, examine rear windows, or trace a pavement route. Serve `shared/index.html` over HTTP with all its sibling resources to load detail only where needed. These are exterior studies. Use the district viewer for entering shops.

- **Source** — `plan.json` locates row templates and component binaries. `templates.json` lists their footprints and approaches. Keep input districts alongside the authoring version.
- **Placement** — `addresses.json` records the world-space lot and entrance locations in metres. Placement composes a quarter-turn rotation with translation. The four rotations allow a single corner kit to work on all sides.
- **Detail** — `skyline.glb` provides distant geometry. `square.glb` includes the number of nearby rows specified by `--near`. Both files work without the browser. The browser manages its own moving set of detailed rows.
- **Backs** — `--courts` adds real rear openings, roofs and a planted central space. It also rebuilds the distant rear atlas. The library contains three garden designs. A later run may reuse checked rear layers via `--cache workspace/ward`.
- **Verification** — Check `pavement.json`, `imports.json`, `timings.json` and the rear opening reports. The graph connects street approaches and crossings. It makes no claim about continuous interiors or the walkability of a whole garden.

## Replace one occurrence

Use the current quarter inventory as the revision and the full placement address as the key. An agent that controls one address only needs to output a small JSON patch. Keep the parent and write a separate edition.

```sh
$py - <<'PY'
import json
from pathlib import Path
src = json.loads(Path('workspace/large/inventory.json').read_text())
address = 'Q04.04W/M01'
assert address in src['lots']
change = dict(label='GARNET  TEA ROOM', shop='Tea', paint='Claret', extras=['awning', 'board'])
patch = dict(base=src['base'], edits=[dict(address=address, set=change)])
with Path('workspace/change.json').open('x') as out:
    json.dump(patch, out)
PY
$py thrum.py quarter workspace/garnet --edit-from workspace/large \\
  --patch workspace/change.json --check --viewer
$py -m $city.delta workspace/large/shared workspace/garnet/delta workspace/rebuilt/shared
```

`changes.json` records the requested and actual changes, the count of compiled lots and file reuse. When both editions have HTTP packages, the builder writes a delta. It checks dependency hashes and reconstructs the new package into an empty location. The offline standalone HTML is separate. Keep previous source directories and unmodified caches available.

## Measurements from the development studies

| Measurement | 204 different shops | 1,176 placements |
| --- | ---: | ---: |
| Rows used / row templates | 36 / 36 | 196 / 10 |
| Blocks | 9 | 49 |
| Square extent | 274 m | 610 m |
| Street approaches | 240 | 1,372 |
| Graph links | 540 | 3,108 |
| Crossings | 24 | 168 |
| Distant triangles | 126,274 | 636,006 |
| Detail in the mixed GLB | 8 rows | 4 rows |

The 204-address study included detailed rear exteriors. All 2,145 rear windows passed 64,350 probes. Across the 36 rows, seven rising camera views per row sampled 250,196,688 rays per layer. All 187,695,581 protected street hits and 38,093,935 glass hits retained identical sampled depths. 28,185 background results outside the protected region changed. The assembly used 2,338,601 mixed-detail triangles. On HTTP the starting selection used 24 detailed and 180 distant buildings. The requested resources were 129.69 MB, about 38.05 MB with gzip level 3 on geometry and descriptors. Images kept their existing encoding. The whole gallery file embeds considerably more.

Preparing the three street libraries took about 198 seconds summed over separate cold runs, plus a one-shop revision. The first 36 rear layers took about 61 seconds. A later assembly with cached rear layers and new garden details took 11.76 seconds, or 81.84 seconds with checks and packaging. These stages ran separately. Capture, review and art direction are additional work.

The larger study used simpler backs and reused checked streets. Layout and assembly took 3.76 seconds, including the junction kit. The command with checks and viewers took 13.16 seconds. Changing one of the repeated placements compiled one lot and left 1,175 unchanged. The new assembly took 5.35 seconds, 19.70 seconds through checks and delta generation. The patch inherited 77 files and needed 4.11 MB of compressed replacements and additions. The reconstituted HTTP package matched the new release byte for byte. Timings refer to local runs, with no network transfer, image capture or engine frame-rate measurement.
