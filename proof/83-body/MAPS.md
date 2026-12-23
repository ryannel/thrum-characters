# Follow a pixel into the first hollow

23 December 2026 · Orla · Revised front · [Reported camera](http://127.0.0.1:5204/sculpt/?walk=6e446421a13c594c1060ca8a5b3f5b3433b8dcccc0de0bcfbee3626a582efe9a&crop=1&light=45&region=head&run=hinges&step=1&x=0.06557926600820273&y=-0.4032862927986656&z=8.225769062416125) · [Original normals](http://127.0.0.1:5204/sculpt/?walk=6e446421a13c594c1060ca8a5b3f5b3433b8dcccc0de0bcfbee3626a582efe9a&crop=1&light=45&region=head&run=hinges&source=normal&step=1&x=0.001776&y=-0.394886&z=5.8&backdrop=1) · [Preview](http://127.0.0.1:5204/sculpt/?walk=6e446421a13c594c1060ca8a5b3f5b3433b8dcccc0de0bcfbee3626a582efe9a&crop=1&light=45&region=head&run=hinges&source=normal&step=1&x=0.001776&y=-0.394886&z=5.8) · [Rotated input](http://127.0.0.1:5204/sculpt/?walk=6e446421a13c594c1060ca8a5b3f5b3433b8dcccc0de0bcfbee3626a582efe9a&crop=1&light=45&region=head&run=hinges&source=normal&step=1&x=0.001776&y=-0.394886&z=5.8&feed=rotation) · [Body input](http://127.0.0.1:5204/sculpt/?walk=6e446421a13c594c1060ca8a5b3f5b3433b8dcccc0de0bcfbee3626a582efe9a&light=45&region=head&run=hinges&source=normal&step=1&x=0.001776&y=-0.394886&z=5.8&feed=body)

**The line under the chin has two causes.** The model predicts directions almost parallel to the camera there. The body filter rejects those directions. The original viewer then showed a scoring image with the exclusions blacked out. The model actually supplied values. A later mask switch swapped two different pictures and appeared to add pixels.

## Compare original and processed maps

[Chin normals](http://127.0.0.1:5204/sculpt/?walk=971b3249603e2a01a2c75d0e94d0f7891e4cc27982717887acf7963fefd007d0&run=hinges&step=1&region=head&x=0.002219460227272707&y=-0.33138020833333337&z=15&light=10&mx=0.5022194602272727&my=0.16861979166666666&source=normal&feed=body&split=44) · [Hollow depth](http://127.0.0.1:5204/sculpt/?walk=971b3249603e2a01a2c75d0e94d0f7891e4cc27982717887acf7963fefd007d0&run=hinges&step=1&region=head&x=-0.0027521306818181768&y=-0.3857125946969697&z=9&light=10&source=depth&feed=rim&split=43) · [Preview mask](http://127.0.0.1:5204/sculpt/?walk=971b3249603e2a01a2c75d0e94d0f7891e4cc27982717887acf7963fefd007d0&run=hinges&step=1&region=head&x=0.08336292613636365&y=-0.39482717803030304&z=14&light=10&source=normal&crop=1&split=36) · [Close-up rotation](http://127.0.0.1:5204/sculpt/?walk=971b3249603e2a01a2c75d0e94d0f7891e4cc27982717887acf7963fefd007d0&run=hinges&step=1&region=head&x=-0.00008877840909088386&y=-0.3846472537878788&z=6.5&light=10&source=normal&crop=1&feed=rotation&split=45)

Choose **Depth** or **Normals** in the left pane. **Compare mask** opens the preview. From **Preview** or **Sculpt input**, choose **Compare original**. The unmasked estimate is left of the divider. The chosen processing stage is on its right. The other pane still renders the exported triangles. Drag the divider or focus it and use the arrow keys. Shift takes larger steps, Home and End take it to either edge, and a double click centres it. **Copy link** saves the split position, selected input, camera and mark. **End comparison** keeps the selected stage.

Use **Inspect** for actual values, units and the offset between sample centres. A photo pixel can straddle two map cells. A link preserves the exact subpixel position. The original for a close-up is its own model result. Detail directions use their own 1536-line normal estimate. A slope and a camera-space direction cannot be compared as two colours in the same frame. The filtered body field leaves a gap at the chin. **Filled gaps** shows where a neighbouring value is used instead. Only the original was observed there.

All 697,686 original body depths now use the same grey scale as the processed depth, including rejected samples. On the old display, 35,839 pixels differed by one grey level. All stored floats, inclusion flags and mesh bytes remain unchanged. The browser check hashes the intrinsic images on either side before and during comparison. At screen scale, the close-up rotation had a one-level difference in one channel out of 415,044 compared values. The other three comparisons matched. Ending comparison restored every tested pixel.

## Inspect one point

[Model output](http://127.0.0.1:5204/sculpt/?walk=6e446421a13c594c1060ca8a5b3f5b3433b8dcccc0de0bcfbee3626a582efe9a&light=45&region=head&run=hinges&source=normal&step=1&x=0.0021994134897361&y=-0.33137829912023462&z=15&mx=0.5021994134897361&my=0.16862170087976538&backdrop=1) · [Rejected sample](http://127.0.0.1:5204/sculpt/?walk=6e446421a13c594c1060ca8a5b3f5b3433b8dcccc0de0bcfbee3626a582efe9a&light=45&region=head&run=hinges&source=normal&step=1&x=0.0021994134897361&y=-0.33137829912023462&z=15&mx=0.5021994134897361&my=0.16862170087976538&feed=body) · [Coverage](http://127.0.0.1:5204/sculpt/?walk=6e446421a13c594c1060ca8a5b3f5b3433b8dcccc0de0bcfbee3626a582efe9a&light=45&region=head&run=hinges&source=normal&step=1&x=0.0021994134897361&y=-0.33137829912023462&z=15&mx=0.5021994134897361&my=0.16862170087976538&feed=coverage) · [Filled gaps](http://127.0.0.1:5204/sculpt/?walk=6e446421a13c594c1060ca8a5b3f5b3433b8dcccc0de0bcfbee3626a582efe9a&light=45&region=head&run=hinges&source=normal&step=1&x=0.0021994134897361&y=-0.33137829912023462&z=15&mx=0.5021994134897361&my=0.16862170087976538&feed=support) · [Read both values](http://127.0.0.1:5204/sculpt/?walk=6e446421a13c594c1060ca8a5b3f5b3433b8dcccc0de0bcfbee3626a582efe9a&light=45&region=head&run=hinges&source=normal&step=1&x=0.0021994134897361&y=-0.33137829912023462&z=15&mx=0.5021994134897361&my=0.16862170087976538&feed=support&panel=details&qa=50e5717efb2830c78ce90aec2cbb4afed290c8380035f0f104b85379146bdc81)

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

## Photo contour trial

[Reported camera](http://127.0.0.1:5204/sculpt/?walk=b08f6684f49593ad72bd6735743e05535545ea94186e04a8e060ea97283a45d5&run=hinges&crop=1&light=45&region=head&step=1&x=0.06557926600820273&y=-0.4032862927986656&z=8.225769062416125) · [Right hand changes](http://127.0.0.1:5204/sculpt/?walk=b08f6684f49593ad72bd6735743e05535545ea94186e04a8e060ea97283a45d5&run=hinges&step=1&region=hand1&z=9&x=.384&y=-.089&edge=difference&light=5) · [Ear changes](http://127.0.0.1:5204/sculpt/?walk=b08f6684f49593ad72bd6735743e05535545ea94186e04a8e060ea97283a45d5&run=hinges&region=head&step=1&z=22&x=.060&y=-.369&edge=difference) · [Compare meshes](http://127.0.0.1:5204/sculpt/?walk=b08f6684f49593ad72bd6735743e05535545ea94186e04a8e060ea97283a45d5&run=hinges&step=1&region=hand1&z=9&x=.384&y=-.089&before=1&versus=contour&light=5) · [Inspect hand normals](http://127.0.0.1:5204/sculpt/?walk=b08f6684f49593ad72bd6735743e05535545ea94186e04a8e060ea97283a45d5&run=hinges&step=1&region=hand1&z=9&x=.384&y=-.089&before=1&versus=contour&light=5&panel=details&mode=normal) · [All 28 trials](native-outline.json)

The working mesh is still **Shared edges**. **Inspect → Outline → Changed pixels** shows the effect of a separate fit. Blue marks where it retracts outside the saved photo mask. Gold marks where it extends inside. Clear the overlay to restore the map. **Inspect → Compare with → Photo contour trial** puts that mesh on the left. Both share the camera and light. The measurements in **Section** and **Quality** still refer to the current right-hand sculpt.

**Reading the export.** Mark a point and open **On the exported sculpt**. The first intersection at the original photo pixel centre supplies the triangle number, axial height and triangle normal. The clay shader interpolates the vertex normals, which can soften a bend. Neither colour nor the brightness of a depth preview is a measurement. Reopening the link restores the reading. The solver grid, crop pixels and the photo have different centres.

| Mark | Triangle | Height | Direction change from plane to clay |
| --- | ---: | ---: | ---: |
| [Eyelid (2941, 881)](http://127.0.0.1:5204/sculpt/?walk=6e446421a13c594c1060ca8a5b3f5b3433b8dcccc0de0bcfbee3626a582efe9a&run=hinges&source=depth&feed=body&region=head&x=0.022360703812316696&y=-0.3956500488758553&z=21&mx=0.5223607038123167&my=0.10434995112414468&panel=details&surface=1) | 2,348,786 | 86.087 mm | 10.50° |
| [Chin (2828, 1424)](http://127.0.0.1:5204/sculpt/?walk=6e446421a13c594c1060ca8a5b3f5b3433b8dcccc0de0bcfbee3626a582efe9a&light=45&region=head&run=hinges&source=normal&step=1&x=0.0021994134897361&y=-0.33137829912023462&z=15&mx=0.5021994134897361&my=0.16862170087976538&feed=support&panel=details&qa=50e5717efb2830c78ce90aec2cbb4afed290c8380035f0f104b85379146bdc81&surface=1) | 2,927,163 | 49.563 mm | 1.16° |

The [browser test](h3_inspection_browser.py) compares both readings to an [offline rasterisation](h3_native_review.py) of the actual GLB. A background probe at (120, 120) misses. These checks verify display and registration, without establishing anatomical truth.

**What moved.** [The trial](h3_native_outline.py) reads the saved photo matte and searches for one crossing per existing exterior cell edge. Ambiguous positions stay fixed. Only unsupported boundary vertices can move. A taper ends above the floor. The conservative version leaves half a photo pixel of room on an inward move. It [transfers the original tangent planes](../../pipeline/depth/integration/outline.py), bounds travel to 3 mm and bounds the change in incident triangle normals to 5°. It backs off any move reversing a point where the prior projection agreed with the mask on the native photo or the registered sensor grids. The wider windows supply grid positions. Their direction values stay out of the fit.

Of 11,454 exterior vertices, 6,393 move by a median 0.403 mm and a maximum 2.985 mm. After export every one of the 623,891 measured first hits retains triangle identity and depth. Fifty inferred depths differ by at most 0.015 µm. The measured result stays at 398,217 of 624,446 for both depths within 1 mm and the normal within 5°. The 555 original floor misses still count. All 110 floor marks have the same distance summary.

| Region | Clear crossings | Prior misses | Trial misses | Repaired | New | Retracted pixels | Extended pixels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Whole frame | 35,878 | 3,009 | 1,301 | 1,710 | 2 | 11,192 | 605 |
| Head | 3,955 | 169 | 73 | 96 | 0 | 1,062 | 330 |
| Face within head | 2,650 | 32 | 16 | 16 | 0 | 574 | 327 |
| Left hand in photo | 3,955 | 275 | 174 | 102 | 1 | 688 | 15 |
| Right hand in photo | 4,111 | 913 | 205 | 709 | 1 | 2,485 | 7 |
| Floor | 1,225 | 225 | 225 | 0 | 0 | 0 | 0 |

A miss is a crossing over two native pixels from the strongest clear local colour change, or a crossing that disappeared. Use the same positions throughout. Each extension lands inside the photo mask and each retraction outside. Neither the photo matte nor the colour gradient is independent ground truth. Of 8,245 secondary sample positions on affected triangles, 1,263 no longer intersect. All are outside the matte. All 5,232 previously covered inside it remain covered. This is a geometric test at their sensor centres. Nothing edits the source arrays.

**Why keep it a trial.** Without floor protection the miss count at the floor rises from 225 to 258. A fit without a safety margin or grid checks gives 996 overall misses but removes 314 pixels inside the photo mask. The sharper outline alone is a poor criterion. A strong bend penalty raises neighbouring plane turns over 5° from 3,755 to 9,999. The conservative version brings that count to 3,680 and the shaded count from 804 to 806. Agreement with wider direction estimates is mixed. The more aggressive all-grid variant has 1,010 misses, but increases sharp contour turns from 4,664 to 4,746. The conservative version has 4,558. The current mask itself preserves four small enclosed background components where fingers meet. [Right-hand example](http://127.0.0.1:5204/sculpt/?walk=b08f6684f49593ad72bd6735743e05535545ea94186e04a8e060ea97283a45d5&run=hinges&step=1&region=hand1&x=0.4338600852272727&y=-0.08860085227272729&z=40&light=10) · [Raw normal field](http://127.0.0.1:5204/sculpt/?walk=b08f6684f49593ad72bd6735743e05535545ea94186e04a8e060ea97283a45d5&run=hinges&step=1&region=hand1&x=0.4338600852272727&y=-0.08860085227272729&z=40&light=10&source=normal&crop=1&backdrop=1&mode=normal) · [Original projection](http://127.0.0.1:5204/sculpt/?walk=b08f6684f49593ad72bd6735743e05535545ea94186e04a8e060ea97283a45d5&run=hinges&step=1&region=hand1&x=0.4338600852272727&y=-0.08860085227272729&z=40&light=10&edge=sculpt&mode=mask).

## Checking the finger gaps

23 December 2026 · [Marked pixel](http://127.0.0.1:5204/sculpt/?walk=050fc8520b8c0a016490843a99c70236421dded6b0f29805c483033f261dd44d&run=hinges&step=1&region=hand1&x=0.4340376420454546&y=-0.08848248106060608&z=40&light=10&mx=0.9340376420454546&my=0.4115175189393939&edge=difference&panel=details) · [Keep scoring samples](http://127.0.0.1:5204/sculpt/?walk=050fc8520b8c0a016490843a99c70236421dded6b0f29805c483033f261dd44d&run=hinges&step=1&region=hand1&x=0.41486150568181823&y=-0.08552320075757575&z=40&light=10&before=1&versus=contour&panel=details) · [Wider fourth cut](http://127.0.0.1:5204/sculpt/?walk=e92f8e813d992f14c643cd4cec708cdfbf8504bd9e4d262cd251335a486fcfa0&run=hinges&step=1&region=hand1&x=0.41486150568181823&y=-0.08552320075757575&z=40&light=10&before=1&versus=contour&panel=details)

The [previous trial](#photo-contour-trial) checked every first hit on the working grid and every prior agreement with the photo mask. It still lost **133 covered samples** outside that mask. Comparing the complete projection on every original scoring grid found 131 on the body field and two on the right hand. A body-grid match alone missed these changes.

The [updated trial](h3_gap_audit.py) also protects hits under the original scoring masks, including the parts outside the photo mask. Here is the full accounting. The grids overlap. These are sample counts, not independent observations.

| Scoring grid | Selected | Already missed | Lost in prior trial | Newly lost with protection |
| --- | ---: | ---: | ---: | ---: |
| Body | 156,505 | 336 | 131 | 0 |
| Head | 341,064 | 0 | 0 | 0 |
| Image left hand | 147,199 | 0 | 0 | 0 |
| Image right hand | 150,765 | 16 | 2 | 0 |
| Foot 0 | 164,266 | 462 | 0 | 0 |
| Foot 1 | 168,536 | 2,420 | 0 | 0 |
| Total | 1,128,335 | 3,234 | 133 | 0 |

All 623,891 measured first hits still have exactly the original triangle number and height. The **1,125,101** already covered scores keep a surface under their rays. This does not imply unchanged normals on the outer edge. The revised fit moves 6,358 unsupported outer vertices by up to 2.985 mm. Misses over two photo pixels fall from 3,009 to 1,332 of 35,878 (1,678 repaired, one new). The prior trial had 1,301. Preserving the extra scores costs 31 net crossings.

**Four openings between fingers.** At each, an isolated background point meets the exterior diagonally. The existing surface has two separate banks at different depths but they coincide in projection. The original opacity mask also preserves these pinches. For a test confined to those four cells, the [cut](../../pipeline/depth/integration/aperture.py) requires a continuous path matching the nearby backing and contrast on both sides. Every affected pixel and sensor centre must also match the backing. Thresholds based on this exposure in [the recorded comparison](gap-audit.json) are a diagnostic. They do not prove depth or generalise to every backdrop.

Intersecting individual triangles with a tapered opening keeps their surface planes. The export adds 16 points and 16 triangles across the four cells, replacing 40 unsupported diagonal positions. The largest triangle direction change from the local cut after float32 export is 0.114°. Geometry remains one open component with no folds, transverse intersections or nonmanifold edges. The helpers check the complete reloaded surface on all 14 registered grids as well as the original photo.

| Gap check | Fewer covered photo pixels from the cuts | Of those, inside photo mask | Newly missed scoring samples | Remaining enclosed background islands at 5,632 × 8,448 |
| --- | ---: | ---: | ---: | ---: |
| Keep scoring samples | 15 | 6 | 0 | 1 of one pixel |
| Wider fourth cut | 17 | 7 | 2 | 0 |

The wider cut loses right-hand map pixels (463, 559) and (464, 559). Only the first is inside the photo mask. The narrower cut preserves both. The latter still leaves one enclosed pixel at photo resolution. The projected separation in the other cells is still narrower than the visible gap. Neither comparison changes a saved field, score mask or the selected hollow. No extra sample earns a pass.

In **Inspect → Outline → Changed pixels**, blue shows removed coverage outside the photo mask, gold shows additions inside it and pink marks the explicitly checked removals inside the mask. Mark one and look at **Trial at this pixel**. Switch off the overlay to restore exactly the same image. **Inspect → Compare with → Photo contour trial** shows the optional mesh at left. The right pane always holds the current sculpt. Keep the next angle closed.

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
.venv/bin/python proof/83-body/h3_native_outline.py --check
.venv/bin/python proof/83-body/h3_native_review.py --check
.venv/bin/python proof/83-body/h3_gap_audit.py --check
.venv/bin/python proof/83-body/h3_gap_review.py --check
.venv/bin/python proof/83-body/h3_map_compare.py --check
.venv/bin/python proof/83-body/h3_inspection_browser.py --browser "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
.venv/bin/python -m unittest tests/test_body_map_inspection.py tests/test_body_native_outline.py tests/test_body_aperture.py tests/test_body_map_compare.py
npm test
```

For a new saved bundle, use [map inspection](../../.agents/skills/thrum-map-inspection/SKILL.md) before fitting. The [strict intake check](h3_inspect_capture.py) exits 2 on this exposure. Applying the steep-angle threshold alone would open 30 interior components in the full-body colour silhouette. This simulation uses a separate colour prior, so its counts differ from the actual combined filter. The two preview stages do not approve the front.
