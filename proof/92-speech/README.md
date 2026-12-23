# 92 · Do the lips actually meet when the voice changes?

Replace study 90's jaw pulses with a time-dependent set of independent jaw, lip and tongue curves on the editable body. Keep the same head, eyes, profile layer, body, clothes, walk and chair. The user can swap the audio and action on the same runtime file. The WAV and cue JSON travel alongside the GLB. The mesh remains useful without a speech synthesizer or audio plugin.

[Audio2Face-3D](https://github.com/NVIDIA/Audio2Face-3D-SDK/blob/main/docs/README.md) is a useful learned regression and diffusion comparison to make later. Here the falsifiable question comes first. Can this rig physically seal, vary its articulation and retain the animation after export? [JALI](https://dgp.toronto.edu/~elf/JALISIG16.pdf) and [Creating speech-synchronized animation](https://pubmed.ncbi.nlm.nih.gov/15868833/) motivate separately overlapping jaw, lip and tongue gestures. This implementation uses a small original table and analytic dominance curves. No imported performances.

## Development and freeze

* Develop on Mara, Ivar, Orla, Arun and Ren. Two new scratch lines use the same timing rules for everyone. Approach says “Maybe we can help.” Reply says “Let me show you.” Use two fixed demonstration timbres from the existing recipe frame as a test convention only. These are unrelated synthetic voices with no claim of likeness or approved casting. The English token inventory is limited to this pilot. Use explicit phonetic transcripts and cached speech timings. Do not equate neural token durations with a forced acoustic alignment.
* Declare the extra “Put it back, please.” before freeze and reserve both its synthesis and the two test people for transfer. Compare both development lines plus that line on Sanaa and Lev. No per-person parameter changes. No learned target frames. ReachControl remains the deliberately sliding negative test with previous jaw motion.
* Use the study 90 Blender master. Reuse the HM08 wet margin topology from lip_rings and lip_seal. Compute Catmull-Clark limit stencils at the actual half-step path between rings. Match at common lateral coordinates, accounting for unequal vertex counts. Solve a sparse position and Laplacian penalty for vertical and depth residuals separately on rest, pressure, smile and their interaction. Target .018 mm of clearance. Keep these edits as named cage keys. Derive a blade lift from the fitted incisor edge and root distance. The arches still use the previous morph approximation to a hinge. No claim of correct jaw biomechanics or collision-free tongue.
* Study 90's animation was much too wide at M on Mara and too late at B on Ivar. The initial solution left up to 1.203 mm² of projected inside surface at intended closure and a small negative vertical gap on Orla and Ren. I tracked one leak to the mouth corner from below. Extend support into the corners and include a pressure × smile term. Increase anticipatory rounding, reduce the competing smile on rounded sounds and start the camera move earlier. Keep the earlier angular path to preserve gaze. First camera movies are retained locally under .cache/speech92/first-camera and previous comparisons in v1.
* The first alternate animation exported 156 skeleton tracks and **zero** morph tracks. Bind a muted NLA strip per compatible data block and slot before exporting ACTIONS. Now all five affected mesh tracks are present. Verify a fresh Three.js import with Khronos validation, identical contact summaries across the two speaking clips, persistent Profile, and a nonzero independent tongue channel. The extra controls remain editable in the Blender master.
* Register the pre-deformation exported vertices against the expected subdivision limit, with .05 mm maximum correspondence error allowed. Read the actual skinned vertices back at token centres and ±10 ms around each bilabial, along with neutral and smile. Measure maximum Euclidean mismatch on the central 60% of the wet edge. Rasterize teeth and tongue at 8 samples/mm from three angles against the entire skin. Visible area is a projection, not a penetration test. The depth test also sees the gum shell. Some residual area remains in angled views. Do not use a threshold to hide it.
* The original study 90 pulse control leaves a maximum separation of 10.66–17.64 mm at the first line's intended closures. The second pass has .035–.039 mm on the same five people, with positive vertical minima at the sampled central stations. Worst inside area .563 mm², still visible under magnification. W and U now round more clearly. The eyes and enamel are bright, the tongue is rudimentary and the smile still lacks movement-dependent lines. Motion timing is approximate. No production claim.

## Offline replay

Obtain the study 90 private outputs first. For the one-time voice experiment, install onnxruntime 1.23.2 in .cache/speech92/lib and run provision.py with network access. The files are pinned in that script. The [duration-enabled Kokoro export](https://huggingface.co/monolithdm/kokoro-82m-kora) and [voice vectors](https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX) have Apache labels. Keep voice files, synthetic audio, private subjects and all results out of git. Independent release review still required. Each duration frame is 600 samples at 24 kHz. Check that the entire waveform length matches the token sum, then cache complete seven-second tracks. Token boundaries include silence and punctuation. [Timing caveats](https://github.com/hexgrad/kokoro/issues/113).

Run from repository root in bash. Tested with the same Python environment and local Chromium as study 90.

```sh
export THRUM_OFFLINE=1
s=proof/92-speech
people="mara ivar orla arun ren"
.venv/bin/python -m unittest tests/test_take_voice.py
.venv/bin/python $s/scratch.py Approach Reply
.venv/bin/python $s/build.py $people
.venv/bin/python $s/audit.py $people
STUDY=92 node proof/84-take/check.mjs $people
.venv/bin/python $s/view.py   # separate terminal, loopback only
.venv/bin/python $s/review.py $people
.venv/bin/python $s/player.py mara
for line in Approach Reply; do
  .venv/bin/python proof/90-relief/movie.py --root .cache/speech92 --port 5292 --asset speech --rate 30 --clip "$line" $people
done
# Only after freeze
.venv/bin/python $s/scratch.py Pickup
.venv/bin/python $s/build.py --third sanaa lev
.venv/bin/python $s/audit.py sanaa lev
STUDY=92 THIRD=1 node proof/84-take/check.mjs sanaa lev
.venv/bin/python $s/review.py sanaa lev
```

[Open the player](http://127.0.0.1:5292/?asset=speech&person=ivar&room). Enable audio explicitly and switch actions. The new private study folder is .cache/speech92/NAME. Review compare.jpg and the fully decoded stills next to each MP4, along with contact.json, publish.json and audit.json. Development synthesis .83–1.05 seconds per line and voice. Blender publishing about 6–9 seconds per subject. About 35–45 seconds to render, mux and decode each 30 fps movie on the local Mac. $0 external spend.
