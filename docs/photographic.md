# From selected portraits to a cast

Orla uses a compact face fit and an observed groom. Every person gets a fresh sculpt, face registration, textures, eye and mouth geometry, skin response and hair. The reusable template supplies a common control layout and estimates any missing expression targets on the compact route.

## Plan a batch

Start with the [local installation](../README.md#rebuild-from-local-captures). For casting, generate independent text-only candidates in ImageGen. Describe one adult with a level gaze, relaxed lips and a plain background. Ask for soft, even illumination from all sides, a balanced forehead and cheeks, no shadow beside the nose and no specular streaks. Keep natural skin colour variation, hair and freckles. Specify the face proportions, hair, eye colour and any distinctive features. Leave room above the crown, on both sides and under the chin. Choose once at native size. Inspect the lids, individual lashes, hairline, skin and mouth. Repeating an edit can change the skin pattern. Keep the chosen file and prompt together. The build takes one approved portrait per ID. The casting tool has no role in the offline replay.

Copy [the sample](../examples/photographic.json) next to a directory named `portraits`. Paths are relative to the manifest. Each ID is unique. An optional `recipe` path points to a complete recipe based on `templates/recipe.json`. Set the intended age and puppet scale there when known. A resumed subject can use just its ID.

```json
{
  "subjects": [
    {"id": "june", "image": "portraits/june.png"},
    {"id": "kit", "image": "portraits/kit.png"}
  ]
}
```

Check the proposed work with no writes, secrets or provider calls.

```sh
python thrum.py create --manifest cast.json --photographic --basic --hair recipe --hair-study --plan
```

| Fresh photographic head including retexture | Images | Studio jobs | Evidence |
| --- | ---: | ---: | --- |
| `--basic --hair recipe --hair-study-rgb` | 26 | 3 | Four captured poses and an isolated hair sheet |
| `--basic --hair recipe --hair-study` | 34 | 3 | Orla's route adds eight hair fields |
| Same plus `--hair-roots` | 36 | 3 | Two more images for a fitted growth area |
| `--fitted --hair recipe --hair-study --hair-roots` | 139 | 3 | Full camera, expression, oral and scalp studies |

These are requested outputs before retries. Casting and optional validation views are separate. The compact route uses 13 foundation captures, a hair mask, six colour views, five normal fields and nine isolated hair outputs. Each Studio job supplies the sculpt, its retexture or the hair volume. Use `--fitted` when close dialogue, an unusual dental profile or a signature expression needs individual evidence.

After authorizing the paid capture and setting up the [provider handoff](build.md), run the chosen plan. The two compact portraits above request 68 images and six Studio jobs before retries. The default lighting check could request up to 22 additional images for this pair. Set `--shadow-retries 0` if that additional spend is outside the budget.

```sh
python thrum.py create --manifest cast.json --photographic --basic --hair recipe --hair-study --adapter pipeline/studio_codex.mjs --max-images 68 --max-studio-jobs 6 --jobs 2 --render
```

The limits apply to missing planned outputs before the batch starts. They cannot limit charges for retries or requests already in flight. A provider spending pause interrupts the image queue. Inspect the run journal, outstanding plan and account status before resuming. Use the same command after an interruption. Add a subject ID after `create` to select one manifest entry. A changed portrait requires a new ID. Each completed ID is validated and published independently. The batch stops at a failure and retains the last published assets. The next run reuses valid recorded captures. `--jobs` controls concurrent level checks.

## Check the lighting before fitting

Keep the chosen portrait as identity evidence. For new colour plates the generator asks for intrinsic diffuse colour, even exposure and no baked shadows, highlights or occlusion. It checks the response **before caching it**. For a frontal face the check compares corresponding skin regions, forehead to cheeks, and each wall of the nose at several heights. It checks every panel of a speech strip and the front panel of a turnaround. The off-axis test can only catch a broad light gradient over the exposed scalp. A missing face or unusable silhouette also fails. Detail crops and UV sheets get the prompt but have no comparable head test. Depth, normals and hair masks use their own contracts.

The default `--shadow-retries 1` allows one additional paid generation per rejected output. A retry uses the original references and the failed regions. A failed result never becomes an input to the next attempt. With `--shadow-retries 0` the first rejection stops the capture. The highest setting is 2. Check `lighting.screenedOutputs` and `lighting.maxExtraImages` in the plan alongside the requested output count. These retries are outside `--max-images`. A spending pause stops requests. The receipt for a successful plate records the lighting measurements and any rejected attempts. Use zero retries if only the initial outputs are authorised.

Existing inputs are reused. Inspect them without replacing or purchasing anything.

```sh
THRUM_OFFLINE=1 .venv/bin/python scripts/audit_capture_light.py ren orla --all --out .cache/capture-light.json
```

Treat flags as locations to inspect. A real pigment difference can look like lighting and a local shadow can escape the test. The atlas build uses registered views and facial orientation to reduce supported differences on old and new captures. In the viewer, compare **Flat** with **Lit** at a fixed camera, then switch off **Hair** and inspect **Clay** and **Normals**. Check an expression as well as rest. The mouth texture can bring back illumination absent from the neutral skin. See the [five-head comparison](../proof/63-lighting/README.md).

## Protect the original face

1. **Keep the chosen portrait.** A text-only four-up sheet can change the face. The capture stage uses the chosen image for identity, with separate neutral and expression evidence. A second-generation sheet never replaces the casting original.
2. **Register each angle.** Nano Banana supplies the neutral head, colour views, eyes, mouth and field images. The fitted cameras and occlusion tests determine where to use each view. The photographic profile projects the supported pixels into UV space locally. Weak coverage falls back to the existing atlas. See `pipeline/registered_atlas.py`.
3. **Separate freckles from shape.** Align landmarks and intersect the skin masks before transferring local colour detail. The transfer suppresses high contrast borders, distorted triangles, lighting shifts and hair. Depth and measured normals supply the relief. This avoids applying two extra colour-gradient normal passes to the same freckles. See `pipeline/portrait_pigment.py` and `pipeline/skin_relief.py`.
4. **Fit motion with evidence labels.** The compact fit uses seven registration views and four actual pose studies. For the other fifteen targets the common template contains median changes relative to neutral in pupil coordinates, lip curves and anatomy estimates. The rig fits those changes to the current face. The estimated poses have zero photographic confidence. The strain atlas uses the captured stretch and compression. Record both sets in `compact-fit.json`, the runtime and the review. The full route keeps the original nineteen-pose requirement.
5. **Build the groom.** Use the visible silhouette when a portrait crops the crown. Cross-check the back and profiles in the isolated views. Project the strongest asymmetric locks only where the evidence supports them. Check unsupported paths passing over the eyes against both frontal images. The solver estimates colour from interior hair pixels and bounds the glint correction. With no scalp study, growth is estimated on the fitted head. See the [hair guide](hair.md).
6. **Check the exported rig.** Run the same contact, eyelid, self-intersection, dental, sweep and asset checks on all three levels. Check the Blender round trip, hair bindings, wind and expression motion. Inspect the linked review against clay and colour renders. An `inspect` report lists uncertain observations. Preserve it until each is resolved. A failed geometry check blocks publication. Change the shared script or collect better evidence and rerun the batch before considering any local exception.

## Add another person

Put a new portrait at `portraits/next.png` next to this `next.json`. The loader uses the standard recipe when you omit the recipe path. Use a fresh ID for a different identity.

```json
{"subjects":[{"id":"next","image":"portraits/next.png"}]}
```

```sh
python thrum.py create --manifest next.json --photographic --basic --hair recipe --hair-study --plan
```

Check the plan and the portrait before authorizing a capture. With the provider handoff configured and that plan approved, use the same arguments with the adapter and the approved limits. A new compact subject with the full hair study has this command before retries.

```sh
python thrum.py create --manifest next.json --photographic --basic --hair recipe --hair-study \
  --adapter pipeline/studio_codex.mjs --max-images 34 --max-studio-jobs 3 --jobs 2 --render
```

To pick up later pipeline changes, replay the saved inputs. No artist pass or beard switch is required. Use `--plan` first to identify missing inputs. Keep the same ID and capture mode.

```sh
python thrum.py create --manifest next.json --photographic --basic --hair recipe --hair-study \
  --offline --max-images 0 --max-studio-jobs 0 --jobs 2 --render
python thrum.py status next
python thrum.py review next --out .cache/portrait-review --url http://127.0.0.1:5189/
python thrum.py hair next --verify
python thrum.py hair-review next --out .cache/groom-review --url http://127.0.0.1:5189/
```

Inspect the mouth at rest, between the smiles, under speech and in profile. The viewer's Smile action uses a point between the gentle and broad poses. The full study remains available. A compact fit uses the observed open mouth to bound an unsupported smile excursion. It still labels the smile as inferred. The inner cheek, teeth and tongue move separately. Compare the contour and colour of an apparent tongue edge over adjacent frames.

The [facial hair guide](facial-hair.md) covers the evidence, runtime levels, export limits and motion checks. Facial hair detection runs during face creation, independently of the scalp hairstyle.

The two review folders collect comparisons without changing the report saved at publication. The face report under `.cache/portrait-review/next` can have additional observations from the matched renders. For a subsequent decision or recheck, use the same output directory. Review several IDs at once by listing them together. With no explicit `--checks` directory, each subject uses its own saved verification results.

### Check repeatability

Take a snapshot after a validated photographic build, then repeat the same offline recipe with unchanged inputs and code. List multiple IDs to compare a batch.

```sh
python scripts/check_replay.py next --out .cache/first.json
python thrum.py create --manifest next.json --photographic --basic --hair recipe --hair-study \
  --offline --max-images 0 --max-studio-jobs 0 --jobs 2 --render
python scripts/check_replay.py next --against .cache/first.json --out .cache/repeat.json
```

The check reruns the publication checks on file identity and compares the saved capture fingerprints, face models, surface maps, viewer code, groom and facial hair. A different input set makes the comparison invalid. A changed runtime output fails the comparison and its path appears in the second JSON. Optional Blender files and their preview renders are verified for each build and reported separately. Use the same viewer code for both checks. A successful repeat says nothing about likeness.

## Read the depth and normals

[Google's dense visual perception guide](https://aistudio.google.com/docs/image-generation#promptable-dense-visual-perception) describes the colour-encoded depth and camera normals. The source PNGs are kept intact. The registration solver calibrates each view's depth scale, offset and normal orientation. It reduces large outliers, compares multiple views and bounds the fitted displacement. A single-image estimate cannot establish physical millimetre accuracy.

```sh
python scripts/pixel_fields.py orla
```

The command exports `exports/fields/orla/front/fields.npz` at input resolution, a comparison image and a JSON report. Use `numpy.load(path, allow_pickle=False)`. Read `depthMeters` for the nominal provider palette distance and `depthMm` for the calibrated camera coordinate on the model. The latter increases towards the camera. `normal` has three calibrated unit components. Compare `meshDepthMm` and `meshNormal` only over `overlap`. Missing values are NaN. `depthAgreement` is a confidence weight. Compact captures have a paired field on the front and supplementary normal views. A full capture can export additional paired views using `--views`.

## Rebuild and review offline

From a replay archive with its inputs installed, the first command verifies the inventory. Remove `--plan` to run the batch. The remaining commands target the fourth example. Browser checks need the [local viewer](../README.md#inspect-the-characters).

```sh
python thrum.py create --manifest examples/replay.json --hair recipe --offline --max-images 0 --max-studio-jobs 0 --jobs 2 --render --plan
python thrum.py create orla --basic --hair recipe --hair-study --offline --max-images 0 --max-studio-jobs 0 --jobs 2 --render
python thrum.py review orla --checks exports/orla/checks --url http://127.0.0.1:5189/
python thrum.py hair orla --verify
python thrum.py hair-review orla
```

Read `exports/ID/run.json`, `published.json` and `review/review.json` alongside the head and groom. Keep the hashes. Only the poses with images can support a direct visual comparison. Test the estimated poses in motion and flag implausible transitions. A visually plausible model can still deviate from a particular person's performance.

For regression work, `python tests/rehearse_capture.py orla` replays recorded responses with a deliberate interruption. `python tests/compact_replay.py ivar mara ren --work .cache/compact-trial --jobs 2` builds anonymous copies with the reduced evidence. The three subjects also contributed to the motion prior, so these checks measure compatibility. Use new subjects to evaluate generalization. Regenerate the shared prior with `python scripts/motion_prior.py ivar mara ren --out .cache/motion-prior.json` and compare against the pinned file before adopting changes.
