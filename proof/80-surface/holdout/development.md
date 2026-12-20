# Checks after the unseen cases

These are development results. [First attempts](first-pass.md), including the early stop on Sanaa, stand as recorded. No extra images, recropping, changes of tolerance, model-driven masks or reference warps. The revised underside camera is reported separately. Use the same camera to compare both geometries.

## Sanaa

The first shape to complete after the loader and volume fixes is [the ten-view surface](http://127.0.0.1:5204/work/sanaa~clean/?view=left135&stage=10&surface=mesh&normals=) `5679a5728d646fbf`. I checked all ten directions in the private viewer, switching both panes between normals and depth, then comparing photo and clay. Close inspection of the left rear shows a second rim behind the lobe. The base has raised corners. The chin and nape are prominent. The upper and lower angles show a lateral point and a large invented base across the throat respectively.

[Refinement](http://127.0.0.1:5204/work/sanaa~clean/?view=left135&surface=mesh&normals=) `8db517bbcae748c9` received the same 30 comparisons, plus left rear and left three-quarter close-ups. The lateral double is reduced. The lower ear still meets the neck in a thick pad with a horizontal underside. From the front, age folds, nose width, hooding and lip seal are recognizable, but the inner eye margins stand too far out from the profile and some folds read as too deep. The back shows a raised edge below the nape, the crown has an excess patch by one ear and the inferred base obscures the underside. The lower edge remains wavy. [Native results](../checks/runs/holdout/development/sanaa/comparison.md) put front coverage at 98.07%, depth agreement at 57.34% (down 6.20 points) and normal agreement at 60.71% (up 1.47 points). All ten views miss the strict gate.

## Lev

The [recovered underside](http://127.0.0.1:5204/work/lev~clean/?view=below&stage=10&surface=mesh) of ten-view export `d9158d553d9c8271` is compared with the [first underside](http://127.0.0.1:5204/first/lev~clean/?view=below&surface=mesh). I inspected all ten clay and normal pairs at the corrected pose, plus depth from below. The face is now seen from below. A deep dip at the front of the neck and tall peaks either side make an inconsistent cut from front and rear. The basal disk hides too much of the throat. There is a crease on the side of the cranium behind the auricle, and a high nose tip. The ear edges need work.

The original final rounding of the corrected geometry failed the pre-storage clearance test. The failed build was **not** put in the viewer. The [log](../checks/runs/holdout/lev-rounding-failed.txt) preserves the failure.
