---
name: thrum-map-inspection
description: Inspect Thrum photographs, silhouettes, depth, normals and first-hit sculpts before accepting any reference or geometry change. Use when an edge is clipped, a mask reveals background, black dots or holes appear, or processing may remove or invent surface detail.
---

# Trace a photo point into the mesh

Start at the exact shared viewer link, including the build, camera and mark. Save that URL before touching a control. For a new capture, pin the exposure, raw arrays, model revision, camera, grids and crop origins. Work offline. Keep the approved images unchanged.

## When reviewing the two photo maps

For Orla use [Front maps](../../../proof/83-body/PHOTO-FRONT.md). Run `THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_photo_finish.py --check` to verify the frozen maps and numerical inspector. Use **Inspect a pixel** on the photo or either map. Switch stages and layers, then **Copy link** and reopen. Check both panels and a quiet control on nearby skin. A missing derivative neighbour can leave a valid direction and height. Preserve that distinction.

Measure the whole silhouette after checking components. On the neutral Orla photo [perimeter.py](../../../pipeline/depth/photo_fields/perimeter.py) flags a 7 × 7 RGB range with vector length below 23. Inspect runs of 12 or more weak positions separated by at most eight contour steps. Tune these thresholds against visible edges for a different background. Look for an actual colour transition sustained on adjacent lines before moving a mask. Show both additions and removals, never extend the geometry by copying the nearest pixel. Compare the marked extremity before and after the correction. A single connected silhouette missed a 55-pixel notch in Orla’s foot.

At a coloured edge, run the [paired controls](../../../proof/83-body/PHOTO-EDGES.md) on the same exposure. Compare several widths along exactly the same complete crossings. Track errors in the whole patch and on unmarked skin. A zero count at one width can hide a wider ring. A fit without both flanks, or one that changes the surrounding shape, cannot establish the hidden surface. Label inferred trials separately.

At a marked composite pixel, use **Check slopes** at the same stage on both sides. Read the direction calculated from adjacent float depths and the difference in degrees. Use `h3_photo_trace.py --link` with the copied URL as one quoted argument to replay the crop weights, optical rotations and height corrections. It does not navigate to the link. Inspect a neighbouring pixel on each side before attributing a jump to blending.

## Before the fit

For a returned H3 bundle run this from the repository root, substituting the folder that contains `fields.json`, `fields.npz` and `image.png`.

```sh
THRUM_OFFLINE=1 .venv/bin/python proof/83-body/h3_inspect_capture.py .cache/body83/turn/feather48 --strict
```

Read the findings even on exit 2. That means review is needed. A checksum, shape or finite-value failure blocks the bundle. Default colour segmentation assumes the study backdrop. Supply `--outline` with a registered binary silhouette for other setups. Inspect both sides of any alternate mask. Avoid guessing a matte from the model's background normals.

- Compare raw gaps with the simulated steep-angle rejection. Find each interior component in photo coordinates. Count invalid vectors, missing depths, unexplained borders and additions. A grazing direction can be valid data.
- Compare signed outline errors against clear RGB crossings. Count uncertain crossings separately. Examine the crown, ears, jaw against neck, arm against torso, cover transitions, finger webs, thigh gap and toes against the floor. Check a quiet control on nearby skin. A shadow line and a true silhouette can differ.
- Check scale, handedness and pixel-centre registration at both the model grid and the original photo. A denser resampled grid supplies no new observations. Preserve raw values and reason codes even when a score excludes them.

## Check a reported hand or face

Use **References** and the named region for a prediction from that part of the photograph. Confirm the selector and dimensions. A link labelled **Body scoring grid** zooms the registered measurements. Keep that link, then choose the close-up at the same mark. Compare **Photo mask** and **Unmasked**, switch between normals and depth, and open **View sculpt input**. A diagnostic depth from a close-up can differ from the actual body input. [The hand comparison](../../../proof/83-body/SEAMS.md) includes the offline navigation test.

## Before sharing

Use [the front replay and viewer](../../../proof/83-body/MAPS.md) for the frozen case. Look through **Model output**, **Preview** and **Sculpt input** at the same mark. Use **Compare original** to sweep across each processing stage. Inspect the sample-centre offset and values, then reopen the copied link and verify the split and stage. Check the original and processed arrays separately from scaled browser pixels. Check every additional body or local input that contributes to the area. Inspect sample coverage. Identify any rotation, registration, range extension and inferred support. Verify numerical values using **Inspect**. Open **Source pixels** to check the original contributors and any nearest-neighbour copy. Distinguish the raw vector, the unit direction used by the filter, the transformed solver slopes and the final geometric normal. Check the pre-cut grid separately from the contact grid. For the archived front, **Section → Check passes** compares alternate pairings of the same four inputs. This cannot earn a better lock or serve as independent evidence. A preview mask may only hide pixels. A painted RGB change on a surviving pixel needs a separate operation and label.

Switch the right side between clay and normals. At a mark, open **On the exported sculpt**. Check the first triangle, height and interpolated clay direction against a separate rasterisation of the GLB at the photo pixel centre. Comparing at a nearby model or solver centre changes the ray. Recheck a known background point.

For an outline change, use **Inspect → Outline → Changed pixels** where available. Turn it off and compare the underlying map pixel for pixel. Count additions and removals inside and outside the photo mask separately. Recheck all first hits and all sensor grids after export. A matched photo silhouette can still uncover scored rays. On all saved camera and crop grids, project the complete GLB before and after the edit. Count prior misses, newly uncovered and newly covered samples under the original scoring masks, including samples outside the photo mask. Check both raw predictions at each disputed edge. In the [four finger checks](../../../proof/83-body/MAPS.md#checking-the-finger-gaps), pink pixels remove coverage inside the original photo mask. Require matching backing colour through a continuous gap and on each removed sample. Keep alternatives that lose originally scored hits separate. An unchanged component count can preserve an old mistake. Inspect every enclosed background component, including diagonal contacts, at the original photo size. Compare separated surfaces in free orbit before calling them welded. Inspect sections along both axes, then examine the meshed edge in free orbit. Repeat on the exported mesh with the original camera and every measured ray. Compare a second prediction, wider window or reserved observation. Record which evidence is independent, which was fitted and which came from interpolation. Inferred points and holes cannot earn measured credit.

Run the browser checks in the replay. Reopen copied links in a fresh page, including a failure. Report the first stage that diverges, location, magnitude, count, consequence for the lock and what remains uncertain. Include the problem link and the same camera on the alternative. Keep the next angle out until the present one is accepted.
