# Evidence for the street workflow

December 2026 development notes for the [offline compiler and public examples](streets.md). These are local measurements for narrow shop houses. They do not predict the turnaround of an arbitrary street commission. The large variables are input quality, review, kit coverage and what must be accurate away from the street.

## Capture decisions

* **An invented street** can use a block brief, a house kit and seeds, with zero images per lot. Change materials, proportions, roof details and trade rules at the neighbourhood level. Spend new art-direction work on landmarks.
* **A street inspired by a reference** can share one broad elevation across many addresses. A second oblique view is useful for depths and corner details. If the second view is generated, compare it against the approved design before accepting differences.
* **A close match to a real street** needs measured control and sufficiently resolved, unobstructed surfaces. Try two overlapping views across each roughly 42 m side, inspect coverage and add two targeted retakes where useful. Separately cover side returns and rooflines. The experiments below support this as a starting budget for this family. They do not establish a universal photo count.
* **An exact building** needs independent evidence for the plan, rear, heights and interiors. If metric capture is the aim, plan an overlapping survey around the object. The [RealityScan camera guidance](https://dev.epicgames.com/documentation/realityscan-mobile/Photogrammetry-Camera-Movement?lang=en-US) describes why coverage and the path around occluders matter.

## What one elevation bought

A generated front elevation resolved 33 upper windows across six shop houses. A separate generated perspective preserved the count but changed apparent window dimensions. On a fresh five-shop design the fitter recovered 26 of 29 upper windows. Three boxes needed explicit annotation and 18 fitted boxes moved or resized by over 30 cm. Storeys, widths, frontage artwork, exposed corners and interiors still need review. The evidence and edits are retained separately.

A real reference was [Phil Nash's photograph of Shops on Bridge Road, Litherland](https://commons.wikimedia.org/wiki/File:Shops_on_Bridge_Road,_Litherland.jpg), 8 April 2021, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The local adaptation uses approximate measurements and fictional shopfronts under the same licence. Ten marked boundaries and an assumed 3.92 m shop band set the scale. The timber detector proposed 16 main casements, three attic lights, four gables and 72 upright segments across nine shops. Three readings required review. The tower pair, roof choices, shop identities, materials, interiors and hidden structure were design input. This example informed development of the detector. It is not an independent transfer test. The public timber recipe is a separate original design.

## Repeatable capture experiment

Six held-out synthetic streets, 36 lots, 242 upper windows. Each side is 42 m long. The camera height was 1.71 m. The two starting views used a distance of 18.48 m. Input includes known boundaries, scale, calibrated views and occlusion masks derived from the simulated scene. The planner selects later angles from predicted gaps, approximating obstructions on the kerb 2.6 m from the wall. It never uses the evaluation window coordinates to choose a shot. The rules were frozen after development on other streets.

A match needs at least 0.50 intersection over union, one prediction per true box. **Evidence** uses image detections, including ambiguous readings, before fitting. **Draft** uses repeated bay spacing, eave checks and inferred openings. A **complete lot** has all its upper windows matched with no extras. This measure says nothing about façade colour, depth, shop signs, roof shape or centimetre accuracy.

| Views per side | Wall canvas covered | Evidence matches / proposed | Draft matches / proposed | Complete lots | Inferred | Review flags | Median analysis |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 overlapping | 89.1% | 175 / 177 | 210 / 210 | 30 / 36 | 33 | 33 | 0.73 s |
| 3 regular | 90.9% | 186 / 186 | 216 / 216 | 31 / 36 | 30 | 30 | 0.82 s |
| 4 regular | 92.2% | 188 / 188 | 216 / 216 | 31 / 36 | 28 | 27 | 0.90 s |
| 5 regular | 93.6% | 193 / 193 | 216 / 216 | 31 / 36 | 23 | 25 | 1.00 s |
| 2 + 1 targeted | 93.6% | 186 / 188 | 214 / 214 | 31 / 36 | 26 | 38 | 0.83 s |
| 2 + 2 targeted | 95.9% | 202 / 204 | 226 / 226 | 33 / 36 | 22 | 52 | 0.92 s |
| 2 + 3 targeted | 97.5% | 207 / 209 | 226 / 226 | 33 / 36 | 17 | 74 | 1.00 s |

Four of six two-plus-two drafts compiled as complete streets with the original style and depth records. The other two were incomplete and stopped for review. The fifth targeted view improved raw support but also raised disagreements. Additional photos should address specific failures. A new picture from a similar position can be less useful than one clear angle around a tree.

In a **separate reanalysis** of these six streets, only the first two views retained controls. The optional automatic aligner accepted 7 of 12 masked follow-ups and rejected all 12 deliberately mismatched shots from other streets. The median of per-shot median wall registration errors was 2.8 cm, with a worst accepted median of 19.7 cm. The resulting drafts matched 225 of 242 targets in 226 proposals, with 32 complete lots. Masks and scale were still supplied. An alignment residual is a consistency check, not independent proof of correct registration.

To run the capture comparison in a new directory, use the following. The generated inputs, method digests, calibration, overlays and scores stay local. This takes substantially longer than image analysis because it includes authoring and rendering the test photographs.

```sh
export THRUM_OFFLINE=1
.venv/bin/python -m thrum_pipeline.buildings.city.research.adaptive workspace/capture-study \
  --seeds 3101 3102 3103 3104 3105 3106 --width 1664 --samples 3
```

## Reality check on independent photos

A separate small CPU-trained detector used the [CMP Facade Database](https://cmp.felk.cvut.cz/~tylecr1/facade/) by R. Tyleček and R. Šára. The [local reader and split](../thrum_pipeline/buildings/city/research/cmp.py) used 277 training images, 26 development images and 75 held-out images. Thresholds were selected on the development partition. Several scales and mirrored copies came from the same input image. The photographs are rectified façades, not continuous streets. The dataset, annotations, derived images and trained weights stay outside the source tree and asset packages.

| Test set | Matches | Proposed | Annotated | Precision | Recall | Complete images |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 75 photographs | 1,991 | 2,153 | 2,709 | 92.5% | 73.5% | 6 / 75 |
| 45 with shops | 1,339 | 1,451 | 1,529 | 92.3% | 87.6% | 3 / 45 |

Median CPU inference was 0.113 s per image. The same one-to-one overlap criterion applies. Only 6 of 75 images were complete. This is the strongest reason to retain a review queue even when individual predictions look convincing. The detector is a research baseline and is not required by the compiler.

## Timing and delivery

Measured on one local Apple Silicon machine using Blender Python. These are individual runs with varying concurrent load. Compilation starts from prepared JSON. It excludes taking or generating pictures, annotation, artistic review, final renders and engine tests. The row benchmark uses a new Python process for each stage. The district timings cover geometry, the static batches, proxies and junction assembly inside one process.

| Work | Elapsed |
| --- | ---: |
| Six plain exterior shops and pavement, cold | 5.28 s |
| Same row, verified lot cache | 0.55 s |
| One sign edit and repack | 1.83 s |
| Furnish one four-storey bookshop with warm exterior cache | 4.62 s |
| 60 shops, ten 42 m rows and crossings, first market kit | 58.06 s |
| Same street with verified cell cache | 0.55 s |
| One new barber shop, 59 unaffected addresses | 3.58 s |
| 38 addresses from mixed sources, revised planting and road surfaces | 36.83 s |

The mixed street spans 156.813 m between end junctions. Its three pairs have 35.001, 53.811 and 42.001 m of frontage on each side, within millimetre rounding. Two rows came from generated elevations, one from the credited photograph, one from the calibrated test above and two from seeds. All 195 upper windows passed the exported structural probes. The all-distant assembly has 13,770 triangles. Displaying the central pair at full exterior detail uses 350,240. The published package with two selectable houses is 143.46 MB in shared resources, or 37.41 MB with the measured gzip compression of buffers and manifests. Images retain their original encoding. This excludes viewer code. The stand-alone HTML embeds resources and has a larger file size. Streaming over HTTP loads detailed rows on demand. These are asset statistics, not frame-rate measurements.

The initial four-storey study has 20 spaces including the private entry, utility rooms and shop, 19 hinged doors, 54 risers and 2.57 m minimum sampled headroom. Seven rising views at 80 pixels per metre compared 6,528,830 ray samples per layer. All 3,572,365 protected street hits and 907,393 front glass hits matched exactly before and after the interior was added. A deliberately displaced control was detected. Back walls and room surfaces can change. Matching sampled depths cannot establish continuous geometric equality, so separate rays check glass, bars, jambs and clear reveals against the design.

A ten-lot transfer run of this floor plan reached all 165 room targets. Each house was checked at 91 door poses and along a sampled stair curve. The browser, GLB and Blender checks are complementary. None establishes a universal floor plan solver or production readiness in an untested engine.

## Seven shops on one terrace

The [seven-shop row](../examples/buildings/seven-shops/layout.json) spans 51.1 m and has 47 upper windows, three three-storey and four four-storey buildings. In the 7.925 m tea room, a 4.44 m rear wing extends one side to 17.18 m. Access to the home passes through the shop before turning into the stair lobby. Three stair pairs climb 58 risers. The swept route from the street to the top studio is 48.45 m long. The barbershop has deeper display bays, so a separate turn in the route brings the camera through a side door into the stair lobby.

| Representation | Triangles | glTF primitives | File size |
| --- | ---: | ---: | ---: |
| Furnished row | 1,231,159 | 3,252 | 151.68 MB |
| Detailed exterior batch | 163,714 | 53 | 24.39 MB |
| Distant row | 1,494 | 1 | 1.02 MB |

Three runs each used a fresh cache, the original public recipes and a separate offline process per stage. The exported hashes agreed across all three runs. These are elapsed times on the local machine. This comparison excludes detection, quality checks, tier generation, viewer packaging and rendering.

| Work in one row | Median | Range |
| --- | ---: | ---: |
| Compile seven exteriors and pavement | 6.87 s | 6.83–8.65 s |
| Replay the same shells from cache | 0.79 s | 0.62–0.86 s |
| Edit one sign and repack | 2.15 s | 2.04–2.28 s |
| Promote the tea room with the original shells cached | 4.95 s | 4.93–5.05 s |
| Furnish the other six and assemble the full row | 20.20 s | 19.83–20.66 s |
| Replay the furnished row from cache | 1.22 s | 1.03–1.43 s |

A separate corrected release took 76.78 s including the exterior tiers from cached shells, glTF and Three.js checks, seven protected-view tests per building, motion checks and viewer packaging. All 125 named spaces and 118 hinges passed. The minimum sampled headroom was 2.63 m. All 4,837,048 protected scene hits and 1,353,724 glazing hits retained the same depths across the seven swaps. Each negative control moved the glazing. Reopening the eight Blender masters and ten GLBs in the additional import test, including headless Godot, passed. These checks cover measured assets and sampled paths. They cannot establish building-code compliance.

The [transfer experiment](../thrum_pipeline/buildings/city/research/retail.py) recorded method and input digests before running. Six three-storey and eight four-storey fresh examples covered the seven fit-outs twice, on frontages 6.797–8.681 m wide. All 250 room targets and 236 hinges passed. Each camera followed 1,001 positions with seven body probes at each position. All masked comparisons passed. It is an in-family transfer test. The upstairs layout, stock and connections remain designed assumptions.

```sh
export THRUM_OFFLINE=1
py=.venv/bin/python
city=thrum_pipeline.buildings.city
src=examples/buildings/seven-shops
$py -m $city.bench $src/layout.json $src/style.json workspace/bench --all-houses
$py -m $city.research.retail workspace/retail --prepare
$py -m $city.research.retail workspace/retail
```

The separate [two-sided street](../examples/buildings/seven-shops/frontages.json) includes a dressed pavement and seven more houses opposite. Adding eight different visits kept all 22 exterior resources byte-identical. With that block detailed, a local HTTP browser requested two files per first visit, one binary and one descriptor. Each visit required 17.08–23.97 MB, estimated at 3.14–4.37 MB with gzip level 3. It requested no additional textures. All 14 exteriors including both detail levels took 48.26 MB, or 17.20 MB compressed. The package with eight interiors was 212.97 MB, or 47.38 MB compressed. The viewer itself is extra. Starting at the skyline also requires loading the detailed pair. The bakery and barber street screenshots matched byte for byte before and after the visit. The standalone file embeds everything and cannot measure network demand.

See also [the city block tests](quarters.md) and [the panorama study](street-photos.md).

## How this relates to current tools

The decision to keep editable controls above generated geometry is consistent with the [SideFX building generator utility](https://www.sidefx.com/docs/houdini/nodes/sop/labs--building_generator_utility-2.0.html), [Epic's City Sample PCG](https://dev.epicgames.com/documentation/unreal-engine/city-sample-pcg-for-unreal-engine?lang=en-US) and [Epic's agent interaction example](https://dev.epicgames.com/documentation/unreal-engine/city-sample-pcg-and-mcp-server-interaction-in-unreal-engine?lang=en-US). Addressable recipes make small changes inspectable. Shared materials and a cheap representation for remote blocks follow the pattern of [hierarchical levels of detail](https://dev.epicgames.com/documentation/unreal-engine/world-partition-hierarchical-level-of-detail-in-unreal-engine). [OpenUSD references and payloads](https://openusd.org/release/glossary.html) are a useful option for larger authoring teams. These examples ship Blender and glTF assets.

Recent research also explores [recovering openings from street imagery](https://www.sciencedirect.com/science/article/pii/S092658052600083X), [executable building programs](https://arxiv.org/abs/2611.03143) and [editable façade elements](https://arxiv.org/abs/2612.25137). The last two are preprints. They motivate separating uncertain image evidence from the geometry program. They do not establish a standard number of photos or a single industry workflow.
