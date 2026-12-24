# Nessa · direct photography to an articulated character

24 December 2026. A new fictional adult for the production pipeline. The working name is provisional. The requested test is a curvier build with visible fine facial lines at rest. The study is separate from signed portraits and the Orla E sculpture. The original, every new angle and every edit remain fully covered in an opaque blue two-piece sports swimsuit. No existing cast member is an input. Sanaa and Lev stay reserved. Keep all imagery, checkpoints, receipts, caches and blends private.

[Casting trials, comparison protocol and rental closure](CASTING.md) · [Headless processing and replay](WIRING.md). The first 48 Krea studies are retained. [Selected design, camera choices and sensitivity tests](CAMERAS.md) follow the single-prompt decision. See also [the portrait camera and volume comparison](CAMERA_FIT.md), [the separate profile experiment](PROFILE.md), [editable garment clearance](CONTACT.md) [finger spacing under detail](HANDS.md) and [sensor sensitivity, timing and rental totals](SENSORS.md).

The [portrait, eyelid and gaze study](PORTRAIT.md) includes the offline build sequence and the rejected variants. Continue with the [body layers, facial contact and portable motion study](MOTION.md), [portrait microdetail](DETAIL.md) and [optics, blink and gaze](EYES.md). The [first measured performances](ACTING.md) adapt the actual jaw and fit positive, negative and speaking poses while preserving neutral.

## Method and evidence

1. Ask Krea 2 Turbo for the character using only text. No pose conditioning, identity adapter, image input, second sampler, upscaling pass or reference stylization. Compare the same seed across descriptions. Use one description per crop across views and change the gaze and camera sentence. Record drift. The generated images are related design hypotheses. They cannot establish ground truth about an individual.
2. Use MiniMax H3 **Image** for explicit, limited edits. Preserve the Krea face and proportions as separate sources. Compare the result in profile as well as the front. Reject changed anatomy, inadequate coverage, accidental hair, new camera geometry or an apparent change of person. A pin denotes a working hypothesis until creative sign-off.
3. Fit the anatomy, unconstrained shape observations and camera-space fields as in [study 98](../98-sculpt/README.md). Check a finished neutral face in clay using the original portrait, hairless edit, normal estimates and geometry under changed light. Separate observed detail, statistical completion and invented pores. Test motion after reloading the master and runtime.
4. Only then derive facial performance targets, first a smile and sadness, checking mouth opening, cheeks, eyelid and brow motion, tooth exposure, folds and neutral return. Bone-driven jaw motion constrains the fit. Treat a full expression as a combination of editable controls.
5. The old knee has bone weights and shape corrections. To test the user's structural hypothesis compare a matched bend with moving knee centres, patellar tracking, muscle and tendon paths, then compliant tissue. Keep the rig structure, offline simulation and runtime data distinct as described in [the vision](../../vision.md).

## Why these settings

- The other session's [Krea experiment](../83-body/KREA.md), [turns](../83-body/KREA-TURN.md) and [latest notes](../83-body/KREA-QUALITY.md) make a useful distinction. A repeated seed can reproduce pose-conditioned results while the conditioning changes body proportions. An H3 trial retained facial markings but reduced profile bust projection, under-rotated an oblique and missed the intended low view. Those files may be untracked in that session. No code in the new generator depends on them.
- [Media Lab's prompt blocks](https://github.com/ryannel/media-lab/blob/e7d006f8693d1c4ff3f399f59c155e5f07781137/.agents/skills/synthetic-character/references/prompt-blocks.md), [gaze tests](https://github.com/ryannel/media-lab/blob/e7d006f8693d1c4ff3f399f59c155e5f07781137/.agents/skills/synthetic-character/references/turnaround-angles.md) and [sizing notes](https://github.com/ryannel/media-lab/blob/e7d006f8693d1c4ff3f399f59c155e5f07781137/.agents/skills/synthetic-character/SKILL.md) indicate that a gaze target helps turn the head, body profiles land more easily than tightly cropped portraits, and increasing resolution or step count can change the subject. Their high-resolution sizes and 12 steps are experimental leads. The [official Krea baseline](https://github.com/krea-ai/krea-2#inference) is eight distilled steps. Use the other session's ComfyUI Euler simple sampler at CFG 1, Qwen3-VL 4B, the scaled FP8 Turbo weights and Wan 2.1 decoder. Camera, skin microstructure, slight asymmetry and local colour supply realism cues.
- [MiniMax still model](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image) and [reference instructions](https://github.com/MiniMax-AI/MiniMax-H3-Image/tree/main/skills/h3-image-prompt-writing). Use image conditioning, explicit ownership of each property and six LCM steps. The general Media Lab H3 skill covers the video family. The still model has separate terms and weights.

## Rights

Check before production distribution. The [Krea community terms](https://www.krea.ai/krea-2-licensing) cover the model and outputs. The commercial ceiling is below USD 1M trailing 12-month company-wide revenue including affiliates. Review attribution and distribution obligations separately. Apache terms on the implementation do not clear weights. For [H3 Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/main/LICENSE) the excluded territories are the US, UK, EU and South Korea, including restrictions on output use. Prior written permission is specified for hosted service or annualized revenue over USD 1M. Review the commercial display and downstream terms. Use the prior [reported project waiver](../83-body/H3-IMAGE.md) for private experiments only, on a Canadian worker. I have not inspected a written commercial release for this character. See [provider notes](../../docs/provider-terms.md).

## Capture controls

Use the repository Python environment from the repository root. Start offline. Planning writes only new named recipes under `.cache/take100/runs`. A differently configured existing name fails closed.

```sh
p=.venv/bin/python
s=proof/100-cast
THRUM_OFFLINE=1 $p $s/original.py draft
THRUM_OFFLINE=1 $p -m unittest tests/test_cast_capture.py
```

`lease.py` is deliberately separate. Only a new acquisition calls `launch`, `render` or `close`. Each lease is confined to an individual secure Canadian GPU with an immutable provider stop. A40 in CA-MTL-1 was quoted at $0.59/h plus 160 GB ephemeral disk at $0.10/GB-month. No network volume. SSH alone is exposed. The loopback server hashes downloaded weights and disables external custom nodes. The controller archives the graph before the request, checks the exact graph in the returned history, rejects sampler cache hits, checks dimensions and the worker digest, and saves each original immediately. `get` retrieves a completed job without resampling. Use `status` and `recover` after an uncertain launch. Never repeat a paid request to inspect a completed frame.

Only the scripts and study notes are intended for version control.

## First Krea pilots

The first five trials and four reframes were returned with stock Turbo, a single decode, 8 steps, seed 707 and no guiding images. The three description variants at 1024 × 1792 all cropped the lower legs. Portrait variants at 1024 × 1280 retained detail but turned the head about the same way. On the second body set, opening with the build and explicitly asking for visible boards in front of the toes yielded four of four entire figures. The second version also thickened the waist. The early oblique attempts turned only the head. These are rejects for body calibration. See `review/early.jpg`, `review/portraits.jpg` and `review/framing.jpg` under `.cache/take100`.

```sh
THRUM_OFFLINE=1 $p $s/longshot.py
THRUM_OFFLINE=1 $p $s/replay.py build0 build1 build2 portrait0 portrait1 walk0 walk1 walk2 walk3 --show
THRUM_OFFLINE=1 $p $s/sheet.py reframed walk0 walk1 walk2 walk3 --height 620
THRUM_OFFLINE=1 $p $s/calipers.py stance1 walk0 walk1 walk2
```

Startup included approximately 3 min for SSH. The first Python system install refused to change the managed base environment. The controller now creates a local virtual environment with inherited libraries first. The initial readiness wait elapsed before any submission. Krea started while H3 was still downloading. All weights were hash checked. The installed GPU software inventory is `lease/first/versions.txt`. Nine successful images took 199.5 s of reported model time, with 43.45 s cold vs 20.88–21.59 s warm for the full-body drafts. Four offline tests cover immutable plans, missing bindings, scope and corrupted inputs. Accounting is cumulative across setup, runs and teardown in `replay.py`. Do not bill each conditional model stage separately.
