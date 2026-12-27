# From a street photograph to editable buildings

Use one picture per visible **run of wall** as a first pass. A run can include several addresses. Start with a clear front or a broad oblique view and a known length. Split at corners, bends or big setbacks. Supply another view for each obscured area that matters. Only visible upper openings are measured here. Entrances, roof construction, depth, shop signs and rooms are design decisions unless another source constrains them.

For a new city, first choose the street layout, storey range and style family. Generate the least expensive exterior that covers the intended viewing distance. Spend the capture and review budget at eye level and on buildings people can enter. See [the street commands](streets.md), [tested capture budgets](street-studies.md) and [placing streets into blocks](quarters.md).

## Try a complete example offline

[Ashwick](../examples/buildings/ashwick) is an original synthetic test. There are five houses, 32.2 m of frontage and 39 upper windows. The fitter sees a JPEG, the ground line, total width, four divisions and the number of openings at each height. It has no access to the generating dimensions, materials or depths during fitting.

```sh
export THRUM_OFFLINE=1
py=.venv/bin/python
city=thrum_pipeline.buildings.city
ex=examples/buildings/ashwick
study=workspace/ashwick

$py thrum.py frontage $ex/rules.json $study --desk --build --tiers --check --viewer
$py thrum.py frontage $ex/rules.json $study --shops 75 --build --full H04 --tiers --check --viewer
```

Open `proposed/desk/index.html` under the study to review the elevation. Open `proposed/street/inspect.html` to see the exterior. Open `proposed/shops-75/street/inspect.html#H04` to walk through the four-storey bakery. For a mixed street of houses opposite shops, run the following separately. This example uses the authored Ashwick row and a seeded opposite row.

```sh
$py thrum.py district workspace/ashwick-across --frontages $ex/across.json --enter S01/M03 --viewer --check
```

The input `elevation.jpg` is a 1932 × 1380 JPEG encoded at quality 90 from a Blender render of the original exported model at 60 px/m. To make another target from the same recipe, use a fresh folder and update the digest in a copy of the controls. Rendering on different machines can change the pixels.

```sh
$py thrum.py street $ex/layout.json $ex/style.json workspace/ashwick-source --no-road --tiers --check
$py -m $city.harbour.review workspace/ashwick-source/block.glb plate --width 1932 --samples 9
```

## Fit a different row

Use a local photograph you have rights to use. Keep the image, its source record and the fit in a private study folder. Store a digest with `shasum -a 256 photo.jpg`. Review [provenance](provenance.md) and [provider notes](provider-terms.md) before sharing assets. Keep source and adaptation notices with derived work.

### Mark the photo in a browser

The shortest route from a local photograph is the two commands below, with one offline edit in between. Substitute your image, output directory and saved marks. Use the same input for both commands. For an attributed study, use the limits file with credit fields as input. For a worked example, use `examples/buildings/ashwick/rules.json` in place of `photo.jpg` in both commands.

```sh
$py thrum.py frontage photo.jpg workspace/new-row --mark
# Open workspace/new-row/mark/index.html, mark the row, then choose Save marks.
$py thrum.py frontage photo.jpg workspace/new-row --marks ~/Downloads/frontage-marks.json --desk
```

Enter the length, height and scale assumption. Pick the two ground marks and two height marks, left to right in each pair. The straightened preview accepts clicks to divide the wall and drags to move boundaries. **Equal widths** uses the actual perspective transform when four marks are present. Adjust the window counts per lot. Use **Shared floor heights** on a regular row. You can also enter precise coordinates or work with a flat elevation. With only two perspective marks, preview widths are provisional until the fitter estimates convergence.

The page embeds a reduced preview. The saved JSON contains marks and source metadata. Python checks the full image digest and measures the original. Each new mark set gets a `marks-<digest>` folder with the two replayable control files and a `fit/proposed/` folder. Reuse the two inputs and append `--build --tiers --check --viewer` when the fit looks right. The earlier preview, controls and measurements remain in their own folders. You can also use `--mark` on any saved `rules.json` from this workflow.

### Prepare controls in a script

1. Copy [limits.json](../examples/buildings/ashwick/limits.json) and [rules.json](../examples/buildings/ashwick/rules.json). The image path is relative to the limits file. The limits path is relative to the rules file. Record `credit`, `link` and `license_url` on the limits object when applicable.
2. Use pixel coordinates from the top left, y down. If you annotate a scaled copy, set `markup_width` to its width in pixels. Keep the same aspect and crop. Put two ground points in `baseline`, left to right, at the ends of the run. Give `frontage` in metres and describe the measurement or assumption in `scale_basis`.
3. Choose `flat` for a square-on elevation or `perspective` for one planar photograph. The latter estimates convergence from lines in the image. When you can see a shared sill or cornice, also specify `datum`. The two upper marks must be vertically above the two ground marks, at the same physical height. The example below is a pair of assumed dimensions. It illustrates the format, without referencing a file.
4. Put the **x coordinates at grade** of all internal boundaries in `divisions`. Omit the endpoints. Give `rows` as one list per house, left to right, starting with the first level **above** the ground floor. For example, `[[3,3],[2,2,2],[4,4,1]]` means three houses, the last with an attic light. The first upper row needs at least two bays. Each row supports up to 12, with up to five body levels. A final single light means an attic.
5. For a continuous terrace with common floor heights use `"continuous": true`. Give the same count on each floor of a house. Counts may differ between houses. Choose `"kit": "georgian"` for a raised residential entrance with a fanlight. Omit the kit for canal houses. Use `--shops` to adapt a compatible row to the retail family.

```json
{
  "markup_width": 1420,
  "projection": "perspective",
  "frontage": 34.5,
  "baseline": [[686,781],[1322,664]],
  "datum": {"height": 4.55, "top": [[682,403],[1315,534]]}
}
```

Run `thrum.py frontage rules.json workspace/study --desk`. The entire pipeline runs offline with local dependencies. It estimates the view, rectifies the wall, searches for repeating jamb spacing, jointly fits plausible sill and head heights, then checks image contrast around each jamb. It samples wall colour away from windows. The 23 m working image can have black regions where the source photograph has no coverage.

- `scan/evidence.json` records the source digest, controls, method, file hashes and timing. `scan/wall.png` and `scan/windows.npy` retain the rectified image and evidence. A supplied datum also saves the inverse homography in `scan/datum.json`.
- `proposed/grid.png` shows the fit. Green means stronger support, amber means review, pink means inferred. These are heuristics. A strong response can still be a shadow, a drainpipe or the wrong side of a frame.
- `proposed/layout.json` records divisions, widths, storeys and openings. A box is [horizontal centre within the lot, sill above grade, width, height], all in metres. `style.json` keeps art direction separate. `report.json` lists issues. The initial proposed layout can contain guesses even when it passes the geometry checks.
- `--build` stops for a house with no strongly supported opening or over one third inferred. The editor can move divisions, split and join houses, change rows, correct gables, edit dimensions and save a guide. Use the review field only after checking the evidence. A reason can release a weak fit. It cannot release an invalid wall or a physically incompatible arrangement.
- Run a saved revision with `thrum.py frontage rules.json workspace/study --guide guide.json --desk --build --tiers --check --viewer`. Edited proposals use `edit-<guide digest>` next to the original. Use a fresh study if the input, rules or measurement code change. To replay a saved guide directly on an archived scan use `python -m thrum_pipeline.buildings.city.harbour.trace SCAN NEW_DIRECTORY --guide GUIDE`.
- A draft used in a district also requires `"accept_draft": true` in the relevant frontage record if any windows still need review or are inferred. Inspect the proposal before opting in.

## From upper windows to a business

`--shops SEED` makes a second recipe. It retains the measured divisions and the identity and support of each opening. It aligns repeated bays, limits widths and maintains sufficient floor separation. `changes.json` records every original and fitted box, the maximum displacement in any component and which addresses can take interiors. A change over 30 cm raises a review flag. The original photograph and measured layout remain independent. Choose a new seed or a fresh study for a new design. The conversion refuses to replace an edited recipe.

This kit needs lots 5.3–11 m wide with two or three upper floors, repeated columns and no attic openings or dormers. Stair and room layout require at least 6.7 m of frontage. The kit also checks window gaps and heights. Use `--shops SEED` alone to inspect the design before choosing `--build --full H04`. On a row with many lots, pay for interiors only at selected addresses. A building without interior data still has apertures, frames, glazing and a display behind the storefront. Gables and tall townhouse designs can remain exterior-only.

## Measurements and failure cases

The [reprojection scorer](../thrum_pipeline/buildings/city/research/frontage_score.py) compares independent approximate rectangles in the source image with the envelopes of four projected corners per opening. Matching is greedy one-to-one at intersection over union of at least 0.50. This allows substantial differences in position and size. It tests a visible pattern, not survey accuracy. Supplied counts constrain the guided results. Review flags and actual errors are different measures.

| Study | Supplied information | Result before further tuning | Subsequent development |
|---|---|---|---|
| Ashwick | Known overall span, divisions and counts, square-on render | 22 of 39 upper windows | 39 of 39 after correcting the treatment of central bars and frame edges |
| London corner | Seven houses, assumed scale, ground and cornice points, divisions and counts | 63 of 63, including 17 inferred. Three houses held for review | 50 of 50 after excluding 13 hard-to-see windows from scoring |
| Wilkes Street | Five houses, assumed scale, ground and sill points, divisions and counts | 25 of 30 | 29 of 30 after revising edge fitting. Still 29 after conversion to shops. Largest component adjustment 0.209 m |
| Fitzwilliam Street | Six houses, assumed width, two ground points, divisions and counts | 0 of 36 on the first perspective fit | 25 with two cornice marks, 35 with shared floor heights, 36 with edits. Revised fitting also scored 36 with two houses still held |
| Damrak | Eight houses, assumed width and two ground points, detector path | 6 of 7 divisions within 12 markup pixels, 66 matched of 81 proposed for 90 labels | 86 of 90 after supplying divisions and counts. All four misses on a dark lower row |

The two London rows tested the same frozen shared-height method before development resumed. The other rows used different earlier freezes. The revised scores are development results. No paid calls, model weights or manual window coordinates enter the guided fit. The supplied controls still require work. A separate [independent test on 75 rectified photographs](street-studies.md#reality-check-on-independent-photos) illustrates the difference between good precision per window and a complete building.

For Wilkes Street we also placed both interpretations opposite one another. One side uses raised entrances. The other has five businesses with a furnished draper, bookshop and general store. This is a deliberate design comparison of one photographed frontage. The opposite side, shop identities, stairs, room layouts, street and dimensions are hypothetical.

### How long does it take?

On this machine, the median of three fresh local Ashwick runs was 13.48 s (12.72–18.13 s) including process startup, the editor, five exterior lots, road, batches, distant proxies, checks and offline viewer. The in-process measurement took 0.56 s and compilation of the initial assembly 6.28 s. A cached rerun including the checks and viewer took 7.84 s. A fresh process rebuilding just the three GLBs from cached lots took 1.75 s. An earlier batch before the lamp positioning change took 13.83 s cold and 1.53 s for the GLBs. The three GLB digests matched across trials and replays. With local dependencies installed, time your own row in a new directory.

```sh
$py -m $city.research.frontage_timing $ex/rules.json workspace/ashwick-timing
```

On Nyhavn the detector route took a median 22.00 s from prepared photo and controls to eight exteriors, quay, checks, two detail levels and viewer over three trials. The observed range was 21.59–27.12 s. Cached GLB assembly took 1.44 s. A single sign change took 2.83 s without checks. These timings exclude capture, control placement, detector training, correcting errors, art direction, engine-specific validation beyond the CLI and high-sample still renders. They are local CPU timings, with no promise of end-to-end city throughput.

## Optional detector and extra photographs

This research path estimates divisions and counts from a locally trained window detector. The protected study data and weights are separate from the public example. For a permitted local copy of the [CMP Facade Database](https://cmp.felk.cvut.cz/~tylecr1/facade/) by R. Tyleček and R. Šára, the sequence below trains once and then reuses the weights. The [training code](../thrum_pipeline/buildings/city/research/window_net.py) and [split](../thrum_pipeline/buildings/city/research/cmp.py) describe the expected archive. Use the same image controls as above, without a datum, and `"projection": "cylinder"` for a suitable cylindrical panorama. An additional photograph needs only a local `image`, `image_sha256` and attribution fields in its JSON.

```sh
h=$city.harbour
$py -m $city.research.window_net /path/to/cmp.zip workspace/weights
w=workspace/weights/best.npz
$py -m $h.scan limits.json $w workspace/first
$py -m $h.trace workspace/first workspace/draft
$py -m $h.retake workspace/first workspace/draft/layout.json extra.json $w workspace/second --sequence
$py -m $h.desk workspace/first workspace/draft workspace/review --retake workspace/second
$py -m $h.trace workspace/first workspace/revised --guide guide.json
$py thrum.py street workspace/revised/layout.json workspace/revised/style.json workspace/quay --quay --tiers --check --viewer
```

The older `harbour.propose` route remains for comparison. On a development panorama of Nyhavn it separated eight houses and proposed 92 main upper windows. A first transfer to the Herengracht found eight of eleven interior divisions. It merged pairs of similar façades and left four intervals unresolved. Adding persistent edges and changes in window cadence recovered all eleven on that development row. A chimney was still mistaken for an attic light. A reviewed twelve-house version had 90 upper openings including nine attic lights. These counts exclude dormers.

Use `--sequence` for overlapping groups of houses. It tests order, compatible neighbouring walls, image features and window constellations. An accepted projection is a suggestion. The desk retains competing evidence and leaves the original proposal intact. Repeated windows can register to the wrong address. Check the sides of each house and the uncovered ends of the street.

| Additional view of the same Copenhagen row | Registered houses | Labelled windows matched by projection | Detector confirmations | New support for the original nine flagged windows |
|---|---|---|---|---|
| Second 2014 panorama | 7 of 7 visible | 80 / 82 | 80 | 6 |
| 2023 street view | 7 of 7 visible | 81 / 82 | 71 | 0 |
| Held-out 2007 crop | 3 of 4 visible | 37 / 45 | 36 | 0 |

Together these views support 81 of 92 slots. The 2023 image added one previously unflagged slot. Three flags remained without corroboration. Two were outside all accepted additional views. No accepted sequence appeared in an opposite-bank control. These are different views of the **same** address sequence. They do not measure transfer to another city. In production, target uncovered intervals and corners, then inspect actual ambiguity before asking for another capture.

## Local reference studies

None of the following photographs are needed to run the public examples. The studies change scale, geometry, appearance and setting. Their annotations, renders, attributed models and source records stay in the local workspace.

- [Georgian Terrace](https://commons.wikimedia.org/wiki/File:Georgian_Terrace_-_geograph.org.uk_-_7150486.jpg) by Anthony O’Neil, adapted under [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/). [Wilkes Street Georgian terraced houses](https://commons.wikimedia.org/wiki/File:Wilkes_Street_Georgian_terraced_houses.jpg) by Maggie Jones, public domain.
- [Fitzwilliam Street, Dublin](https://commons.wikimedia.org/wiki/File:Rows_of_Georgian_Terrace_Houses_in_Fitzwilliam_St_Dublin_-_panoramio.jpg) by Lobster1, adapted under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
- [Damrak](https://commons.wikimedia.org/wiki/File:Colorful_canal_houses_at_golden_hour_in_Damrak_avenue_Amsterdam_the_Netherlands.jpg) by Basile Morin, adapted under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). [Herengracht at dusk](https://commons.wikimedia.org/wiki/File:Canal_houses_on_the_Herengracht_at_dusk.jpg) by Z3lvs, [CC0](https://creativecommons.org/publicdomain/zero/1.0/).
- [Nyhavn panorama](https://commons.wikimedia.org/wiki/File:Colourful_fa%C3%A7ades_-_Nyhavn_%28Panorama%29_%2834784192335%29.jpg) and [second panorama](https://commons.wikimedia.org/wiki/File:Panorama_of_Nyhavn_%2824047322088%29.jpg) by Jorge Láscar, adapted under [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). [Copenhagen 2023](https://commons.wikimedia.org/wiki/File:Copenhagen_K%C3%B8benhavn_Denmark_2023_10.jpg) by Ciara Ní Riain, adapted under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- [Nyhavn 9–15](https://commons.wikimedia.org/wiki/File:Nyhavn_9-15_K%C3%B8benhavn.jpg) by Mahlum and [opposite bank](https://commons.wikimedia.org/wiki/File:Nyhavn-Copenhagen.jpg) by Efthimiapapageo, public domain.
