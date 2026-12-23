# Follow a pixel into the first hollow

23 December 2026 · Orla · Revised front · [Reported camera](http://127.0.0.1:5204/sculpt/?walk=6e446421a13c594c1060ca8a5b3f5b3433b8dcccc0de0bcfbee3626a582efe9a&crop=1&light=45&region=head&run=hinges&step=1&x=0.06557926600820273&y=-0.4032862927986656&z=8.225769062416125) · [Original normals](http://127.0.0.1:5204/sculpt/?walk=6e446421a13c594c1060ca8a5b3f5b3433b8dcccc0de0bcfbee3626a582efe9a&crop=1&light=45&region=head&run=hinges&source=normal&step=1&x=0.001776&y=-0.394886&z=5.8&backdrop=1) · [Preview](http://127.0.0.1:5204/sculpt/?walk=6e446421a13c594c1060ca8a5b3f5b3433b8dcccc0de0bcfbee3626a582efe9a&crop=1&light=45&region=head&run=hinges&source=normal&step=1&x=0.001776&y=-0.394886&z=5.8) · [Rotated input](http://127.0.0.1:5204/sculpt/?walk=6e446421a13c594c1060ca8a5b3f5b3433b8dcccc0de0bcfbee3626a582efe9a&crop=1&light=45&region=head&run=hinges&source=normal&step=1&x=0.001776&y=-0.394886&z=5.8&feed=rotation) · [Body input](http://127.0.0.1:5204/sculpt/?walk=6e446421a13c594c1060ca8a5b3f5b3433b8dcccc0de0bcfbee3626a582efe9a&light=45&region=head&run=hinges&source=normal&step=1&x=0.001776&y=-0.394886&z=5.8&feed=body)

**The line under the chin has two causes.** The model predicts directions almost parallel to the camera there. The body filter rejects those directions. The original viewer then showed a scoring image with the exclusions blacked out. The model actually supplied values. A later mask switch swapped two different pictures and appeared to add pixels.

## Inspect one point

[Model output](http://127.0.0.1:5204/sculpt/?walk=6e446421a13c594c1060ca8a5b3f5b3433b8dcccc0de0bcfbee3626a582efe9a&light=45&region=head&run=hinges&source=normal&step=1&x=0.0021994134897361&y=-0.33137829912023462&z=15&mx=0.5021994134897361&my=0.16862170087976538&backdrop=1) · [Rejected sample](http://127.0.0.1:5204/sculpt/?walk=6e446421a13c594c1060ca8a5b3f5b3433b8dcccc0de0bcfbee3626a582efe9a&light=45&region=head&run=hinges&source=normal&step=1&x=0.0021994134897361&y=-0.33137829912023462&z=15&mx=0.5021994134897361&my=0.16862170087976538&feed=body) · [Coverage](http://127.0.0.1:5204/sculpt/?walk=6e446421a13c594c1060ca8a5b3f5b3433b8dcccc0de0bcfbee3626a582efe9a&light=45&region=head&run=hinges&source=normal&step=1&x=0.0021994134897361&y=-0.33137829912023462&z=15&mx=0.5021994134897361&my=0.16862170087976538&feed=coverage) · [Rim support](http://127.0.0.1:5204/sculpt/?walk=6e446421a13c594c1060ca8a5b3f5b3433b8dcccc0de0bcfbee3626a582efe9a&light=45&region=head&run=hinges&source=normal&step=1&x=0.0021994134897361&y=-0.33137829912023462&z=15&mx=0.5021994134897361&my=0.16862170087976538&feed=support) · [Read both values](http://127.0.0.1:5204/sculpt/?walk=6e446421a13c594c1060ca8a5b3f5b3433b8dcccc0de0bcfbee3626a582efe9a&light=45&region=head&run=hinges&source=normal&step=1&x=0.0021994134897361&y=-0.33137829912023462&z=15&mx=0.5021994134897361&my=0.16862170087976538&feed=support&panel=details&qa=50e5717efb2830c78ce90aec2cbb4afed290c8380035f0f104b85379146bdc81)

Use the left pane for **Photo**, **Depth** or **Normals**. The right pane always starts on the exported mesh. The region buttons move the camera. Left and right refer to the image. Press **Mark**, click the issue in either pane and choose **Copy link**. **Inspect** reads that point or the view centre. **Section** follows its visible shape. **Quality** shows the original scores. The earlier saved checks remain under **Inspect → Saved check**.

| Stage below the left pane | Use the selector above the image to see |
| --- | --- |
| Model output | Whole body or a second inference on a close-up of this exposure, including background predictions. |
| Preview | The unchanged field through a photo mask, then only its scoring sample. The rotated preview has one camera correction. |
| Sculpt input | The selected and resampled body values, other predictions, camera conversions, initial depth solves and exact heights passed to the hollow. Sample coverage shows where the body grid relies on infill. |

At photo (2828, 1424) the body field has normal z 0.12896 at (342, 172). The score requires z above 0.16. The solver grid point (685, 345) lacks body evidence. The first solve copies a nearby direction. Its z component in the solver's coordinate system is 0.480971. This is support. Neither the filled value nor a smooth mesh proves the underside of the jaw. The later local fields can still influence it.

**Model output** visualises unit directions, reversing the red channel to match the mesh. The stored numbers use camera right, up and toward the eye. Larger raw point-map z is farther away. The displays make closer values brighter. A monotone curve compresses depth for the screen. Absolute greys differ between body and crop. The value in **Inspect** comes from a lossless tile of the array. Logarithmic heights are decoded for display only. Nearest pixels on different grids can refer to slightly different locations.

## Source pixels

[Chin contributors](http://127.0.0.1:5204/sculpt/?walk=6e446421a13c594c1060ca8a5b3f5b3433b8dcccc0de0bcfbee3626a582efe9a&light=45&region=head&run=hinges&source=normal&step=1&x=0.0021994134897361&y=-0.33137829912023462&z=15&mx=0.5021994134897361&my=0.16862170087976538&feed=support&panel=details&qa=50e5717efb2830c78ce90aec2cbb4afed290c8380035f0f104b85379146bdc81&weights=1) · [Restored eye](http://127.0.0.1:5204/sculpt/?walk=6e446421a13c594c1060ca8a5b3f5b3433b8dcccc0de0bcfbee3626a582efe9a&run=hinges&source=depth&feed=body&region=head&x=0.022360703812316696&y=-0.3956500488758553&z=21&mx=0.5223607038123167&my=0.10434995112414468&panel=details) · [Depth check](http://127.0.0.1:5204/sculpt/?walk=6e446421a13c594c1060ca8a5b3f5b3433b8dcccc0de0bcfbee3626a582efe9a&run=hinges&source=depth&feed=body&region=head&x=0.04215542521994131&y=-0.4479472140762463&z=9&mx=0.5421554252199413&my=0.05205278592375367&panel=section&cut=pairs-y)

On desktop, **Inspect → View** stays next to the two images. Switch maps with the reading open. Expand **Source pixels** to see how the original body samples contribute at this mark. **Copy link** reopens the breakdown. Mark coordinates refer to the photo. The tooltip also gives the body grid address. Pixel indices start at zero.

At photo (2828, 1424) the scorer tests the unit normal z of 0.129010. The value in the original file is 0.12896 before normalisation. The first solve at grid (685, 345) borrows both inputs from grid (685, 343). Its underlying first-depth reading of 56.457 mm mixes (342, 171) at 75% and (343, 171) at 25%. The two pixels on row 172 get zero weight. The actual copied height is taken from the registered, corrected field. Read that separately on **Depth → Sculpt input → Rim support**.

[Recomputing the interpolation](h3_map_trace.py) from the four possible neighbours reproduces all 624,446 first-grid depths within 0.0001 mm and each normal component within 0.0000005. The original weights are 9, 3, 3 and 1 sixteenths. The grid keeps a point with more than 48% valid weight inside the working outline and normalises the remaining weights. 11,049 points use partial weights. The 39 restored eye samples have full support. Of 13,545 first-solve copies, 1,824 fall outside the subsequent floor cut. The remaining 11,721 are shown in gold on **Sample coverage**. Black includes previously inferred positions that the floor cut later removed. Inspect a mark to distinguish them from empty background.

### Comparing the depth passes

On the **same exported mesh**, **Section → Body depths** shows the two depth estimates used in fitting. **Check passes** compares passes 1 and 3 against 2 and 4 after registering each pair to the body depth and resampling with the same valid contributors. The [comparison](offset-agreement.json) uses 1 mm and 5° thresholds. Both pairs come from the same photo and the full fit saw every pass. This check is sensitive to preprocessing. It cannot certify accuracy.

| Test on unchanged geometry | Original two depths | Two disjoint pairs |
| --- | ---: | ---: |
| Incompatible depth readings on visible rays | 80,887 | 13,761 |
| Both depths and direction pass out of 624,446 | 398,217 | 468,124 |
| Head out of 81,807 | 32,679 | 52,454 |
| Image left hand out of 20,497 | 6,309 | 4,189 |
| Image right hand out of 21,147 | 5,479 | 3,465 |

At body grid (739, 106) the original readings differ by 15.187 mm. The split pairs differ by 0.015 mm, but both still miss the sculpt by more than 1.6 mm. Matching only the sampling grid of the original mean changes 398,217 passes to 397,889. The larger score change comes from changing what is compared. Keep the original score.

## What enters the fit

- The image is 5,632 × 8,448. The body fields are 682 × 1,023. [Sample selection](SAMPLES.md) removes weak borders, steep directions and depth outliers. The body stamp uses valid-weight bilinear resampling to 1,364 × 2,046 and restores 39 eye cells supported by the original grid.
- The second depth averages four offset passes, including the first sampling phase. It is registered to the first estimate. The mean is additional evidence from this photo. It is correlated with the first reading. Select each **Depth pass** to see those inputs. The solver shares registration bias, changes perspective coordinates, extends missing support, fits local planes and prepares two depth fields. **Main stamp** and **Second stamp** show the post-extension heights immediately before the sheet and contact refinements.
- Five 768 × 1,024 local normal fields each have one fitted camera rotation. The head rotation is 9.72°. The complete field is visible in **Close-up rotation**, including the model's background. Only local points are sampled. The shared sample for alignment and scoring excludes some of the grid. It is not a map of per-vertex influence. **Close-up slopes** shows the conversion used for the height fit. The separate torso estimate is diagnostic. Close-up depth helps define reliable local samples.
- **Sample coverage** uses the actual body validity and contact grids. Of 624,446 original measurement positions on the stamp, 623,891 reach the exported surface in teal. The floor treatment cuts 555 in red. Another 11,721 positions in gold need inference. [Inspect the foot](http://127.0.0.1:5204/sculpt/?walk=6e446421a13c594c1060ca8a5b3f5b3433b8dcccc0de0bcfbee3626a582efe9a&run=hinges&source=depth&feed=coverage&region=foot0&x=0.185&y=0.439&z=9.6&light=-30). A red sample might be shadow. Teal records a model measurement with support. It does not certify its accuracy.
- The screen shows inputs and the final first hits. Local refinements change the mesh after the stamp. The UI does not assign a causal weight to each input. A complete audit of those steps still requires [the geometry replay](h3_hollow.py).

## Did the mask move the edge?

The old head preview contained 509 lit cells outside the new half-coverage boundary and skipped 680 inside. The new two-step visibility control only covers more of the original field. The [browser regression](h3_inspection_browser.py) compares every channel of rendered pixels, the file identity and camera at each transition. It found zero brighter pixels when clipping to the photo and then the scoring subset on the test cameras. The outline trace is a separate overlay.

The [inspection report](inspection-checks.json) compares transitions against strong local colour gradients. Rows count misses over two native photo pixels on the **same** clear crossings with a unique edge on all three outlines. The windows overlap. A colour jump is an edge cue, not geometric ground truth.

| Region | Clear | Common | Old display | Photo mask | Exported mesh |
| --- | ---: | ---: | ---: | ---: | ---: |
| Whole frame | 36,570 | 35,878 | 7,616 | 290 | 3,009 |
| Face | 2,675 | 2,650 | 367 | 10 | 32 |
| Left hand | 4,006 | 3,955 | 808 | 12 | 275 |
| Right hand | 4,144 | 4,111 | 1,293 | 22 | 913 |
| Floor | 1,772 | 1,225 | 709 | 191 | 225 |

The display follows local foreground and backdrop colours at native resolution. It retains ambiguous points on the prior silhouette and guards connectivity. At the feet it separately tests contact, a narrow dark crease and evidence for a clear skin edge against open air. It keeps 100 of the 110 development marks within two pixels. One is 7.91 pixels away. These marks guided the investigation. The 547 clear floor scans without a shared crossing deserve attention.

No missing vectors or zero depths were found inside the photo mask on the seven saved fields. The strongest normal turn occurs a median 13 pixels outside the colour edge at the crown. All 1,197 informative scans turn more than two pixels outside. This is evidence against deriving the silhouette from normals alone. Changes to the preview leave the original scores, registered measurements and exported GLB unchanged.

## Should rejected pixels drive the geometry?

[Chin contributors](http://127.0.0.1:5204/sculpt/?walk=6e446421a13c594c1060ca8a5b3f5b3433b8dcccc0de0bcfbee3626a582efe9a&light=45&region=head&run=hinges&source=normal&step=1&x=0.0021994134897361&y=-0.33137829912023462&z=15&mx=0.5021994134897361&my=0.16862170087976538&feed=support&panel=details&qa=50e5717efb2830c78ce90aec2cbb4afed290c8380035f0f104b85379146bdc81&weights=1) · [First solve](http://127.0.0.1:5204/sculpt/?walk=6e446421a13c594c1060ca8a5b3f5b3433b8dcccc0de0bcfbee3626a582efe9a&light=45&region=head&run=hinges&source=normal&step=1&x=0.0021994134897361&y=-0.33137829912023462&z=15&mx=0.5021994134897361&my=0.16862170087976538&feed=support&panel=details&qa=50e5717efb2830c78ce90aec2cbb4afed290c8380035f0f104b85379146bdc81) · [All measured outcomes](restore-checks.json) · [Fit](h3_restore_fit.py) · [Audit](h3_restore_audit.py)

Keep the existing front open. The old 682 × 1,023 body mask excludes 3,307 native observations inside the colour silhouette. Of those, 295 lie in the two-pixel border and 3,012 fail the z test. A non-central camera ray changes how obliquely we see a surface. Of those 3,012 directions, 2,968 face their own pixel ray and 1,557 exceed 0.16 along that ray. The centre-axis rule is too crude to describe visibility. The native sensor still does not resolve every fold.

Of the excluded points, 586 have no hit and 2,721 intersect the export. The two depth estimates differ by over 2 mm on 2,042 of the hits. That leaves at most 679 joint matches at a 1 mm tolerance per depth. Only 604 of those have at least one free corner on the visible triangle. The diagnostic pins all previously measured vertices, the corners of each winning measured face and every open bank. It leaves 13,244 vertices available. Recheck all original scores after GLB export. No camera, original score mask or subsequent view changes.

Compare planes at the **original sensor centres**. At 2,338 of the 2,721 hits, the ray falls at a shared edge or corner within 0.0005 in barycentric weight. The alternate angle test requires every incident plane there to agree with the original direction. Triangles behind an occlusion do not participate. The table shows counts. More matches are better. Fewer abrupt turns are better.

| Fit | Both depths | Normal | All adjacent normals | Both depths and normal | Also all adjacent | Adjacent turns above 5° |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Existing front | 66 | 400 | 282 | 17 | 12 | 5,989 |
| Depth alone | 72 | 372 | 259 | 16 | 12 | 6,736 |
| Interpolated directions | 69 | 377 | 277 | 19 | 14 | 4,192 |
| Both interpolated directions and depth | 71 | 373 | 254 | 17 | 12 | 4,885 |
| Local directions and depth | 67 | 378 | 274 | 16 | 13 | 4,352 |
| Lower local influence | 66 | 394 | 296 | 17 | 14 | 5,034 |
| Native angular votes | 66 | 441 | 329 | 17 | 13 | 6,043 |
| Compatible depth only | 70 | 395 | 278 | 16 | 12 | 6,107 |
| Independent direction and compatible depth | 70 | 433 | 327 | 18 | 14 | 6,147 |
| Lower independent influence | 66 | 411 | 292 | 18 | 13 | 5,974 |

The native direction trial gives one vote per ray, divided across adjacent triangles. Agreement improves on the very directions used in the fit. Counts on other sensor grids are mixed. A depth-only correction can move a free point by 3.10 mm, adds sharp turns and loses a joint hit. Neither approach gives a convincing basis to promote a new surface. These are local controls with the interior held fixed. They leave open a fresh joint fit before choosing the support and a real second observation below the jaw.

Replay with `THRUM_OFFLINE=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python proof/83-body/h3_restore_audit.py --check`. The optional `--save` keeps private trial meshes. None replaces the working input.

## Background experiment

At the weakest five percent of the clear face crossings, the actual RGB distance from the local background is 58.91. Substituting a flat white background numerically gives 116.81, dark grey (24) gives 115.36 and black gives 153.28. For Orla a dark neutral background merits a matched test against white. These are colour distances on the existing photo. They do not predict how changing the generated backdrop might affect exposure, reflected colour, identity or surface estimates. No alternate photo was generated.

## Replay

Start with the exact archived Revised exposure, [profile study](profile-study.json) and the existing [viewer server](../81-sculpt/HANDOFF.md#inspect-saved-work-first). Run from the repository root. The first three commands reproduce the private images and numeric tiles, comparing their signed records with the checked-in ones. The Chrome walk expects the working front in the menu.

```sh
export THRUM_OFFLINE=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python proof/83-body/h3_map_sources.py --check
.venv/bin/python proof/83-body/h3_map_inspection.py --check
.venv/bin/python proof/83-body/h3_map_inputs.py --check
.venv/bin/python proof/83-body/h3_offset_agreement.py --check
.venv/bin/python proof/83-body/h3_inspection_browser.py --browser "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
.venv/bin/python -m unittest tests/test_body_map_inspection.py
npm test
```

For a new saved bundle, use [map inspection](../../.agents/skills/thrum-map-inspection/SKILL.md) before fitting. The [strict intake check](h3_inspect_capture.py) exits 2 on this exposure. Applying the steep-angle threshold alone would open 30 interior components in the full-body colour silhouette. This simulation uses a separate colour prior, so its counts differ from the actual combined filter. The two preview stages do not approve the front.
