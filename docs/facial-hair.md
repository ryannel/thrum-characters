# Facial hair from a portrait

Use [the standard photographic batch](photographic.md#add-another-person) for a new subject. Replay the same manifest offline for an existing one. The face build detects facial hair on its own. There is no beard preset or extra paid observation. Running only `thrum.py hair` updates scalp hair.

## Read the evidence

- Compare the chosen portrait, neutral capture and both profiles. The neutral image must retain facial hair, including gaps and lighter stubble. The isolated scalp study excludes beard and moustache. If the neutral observation lost the beard, inspect the capture before trusting a reconstruction.
- The front establishes eligible growth. The detector compares directional detail, continuity and local contrast with nearby skin, including evidence at native sampling. It separates dense growth and short sparse marks. A single dark cheek, a bright rim or the character recipe cannot establish a beard. The lip margin and corners have an exclusion zone.
- Registration gives each accepted source its own view of the surface. Oblique surfaces have weak support in a front projection. The reconstruction uses visible profile evidence around the sideburns and the underside retexture below the jaw. Independently aligned contours can extend a dense edge. The direction, length, curl, hidden surface and exact root positions are estimates. Weak evidence can leave gaps. Long loose beards, braids and beard dynamics are outside this model.
- Check `web/public/characters/ID/asset.json`. A detected beard has a `beard` entry with its level-0 mesh hash, source digests, counts by view, length support and conditioning results. An unsupported face should have neither that entry nor `beard.bin`. The lack of a stream describes the result of the detector. It cannot certify that someone was clean-shaven.
- Binding uses a face triangle and barycentric coordinates. Hair rotates with the changing tangent frame. The build first checks proposed shafts along control paths. It shortens or removes offending candidates and checks the exported geometry again. Keep the matching face, manifest and strand buffer together.

## What appears in each output

| Output | Appearance and motion |
| --- | --- |
| Viewer level 0, combined surface in Beauty | The face carries captured colour. Accepted short hairs use deformed ribbons from `beard.bin`. Supported free tips can extend the silhouette. The scalp toggle is separate. |
| Viewer level 0, other source maps or diagnostic passes | The strand overlay is hidden. Compare the underlying surface separately. |
| Viewer levels 1 and 2 | The face material follows the facial rig at reduced resolution. There are no independent facial hairs. A silhouette or a fine glint can disappear when levels change. |
| Portable GLB at any level | The base texture, standard material channels, geometry and exported clips travel in the asset. Dense growth can change the baked colour and roughness. The Thrum ribbon renderer and its separate binary stream do not travel in a standalone GLB. |
| Blender face and scalp hair scenes | The face carries the baked result. The separate scalp groom does not import the facial hair stream. A close-up of the beard can differ from the viewer, especially under the jaw. |

## Verify a replay

The normal verification pass checks the mesh and strand digests, motion sweeps, and the viewer's actual ribbon buffers for faces with a stream. The following extra checks read a local published head. Substitute a subject ID for `ID`. The pixel test requires the viewer to be running with that same revision.

```sh
actor=ID
head="web/public/characters/$actor"
out=".cache/facial-hair/$actor"
mkdir -p "$out"
python scripts/check_beard.py "$head" --out "$out/motion.json"
for mode in mix smile speech turn; do
  python scripts/check_beard_runtime.py "$head" --mode "$mode" --out "$out/$mode.json"
done
python scripts/beard_pixels.py "$actor" --angles 0 47 -47 88 --steps 9 --frames --out "$out/slide"
python scripts/beard_pixels.py "$actor" --angles 0 47 -47 88 --steps 9 --orbit 1.65 --frames --out "$out/orbit"
python scripts/beard_pixels.py "$actor" --angles 0 -47 47 --steps 13 --frames \
  --peak-step "$out/mix.json" --out "$out/fastest"
python scripts/inspect_speech.py "$actor" --angles 0 25 -47 -60 -75 --visible 0 -47 47 -75 75 --out "$out/speech"
```

Look at the whiskers on both sides of each suspected crossing. The motion check includes the two edges of each shaft and sweeps the intervals between samples against the face, lining, tongue, teeth and gums. The first 0.01 model mm at the attachment is exempt. The check covers linear segments between sampled positions. It does not certify arbitrary new motion, hair-to-hair contact, changes to other geometry or perfectly stable rendering.

`--peak-step` finds the largest change of direction in a verified clip and subdivides just that interval. It keeps the head and camera still, interpolates the public facial controls, and lets the viewer solve the attachment and the corrective shapes at each sample. Inspect the paired skin-only and combined frames. A hair moving with a turning skin triangle can have a large angular change even when its free end moves less than one pixel. Compare jump scores only for identical motions, framing and lights.

For controlled detector tests, run `python scripts/inspect_growth.py --seed 120712 --count 12 --out .cache/growth.json` and `python scripts/inspect_growth.py --seed 491921 --count 120 --oblique-light --out .cache/light.json`. These are synthetic foreground labels and a flat attachment surface. They supplement the real profile and motion checks. Keep newly exposed failures in the regression suite and evaluate changes on fresh cases.
