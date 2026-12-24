# Nessa · direct Krea studies

24 December 2026. All frames from a fictional adult brief. Review locally in `.cache/take100/review`. A choice for testing has no production approval attached.

## Portrait

Use `closeup.py`. One positive prompt with a gaze target, specific feature shapes, natural irregularities, lens and window. With seed 707 and the same one-pass graph at 2048 × 2560, changing the requested bearing produced an almost straight front, a turn and a stronger turn. The last was intended to be a profile but still showed the far eye. `kface.jpg` shows the three. Use the other views to check the silhouette and depth only. The minor asymmetries and freckles cannot be assumed to have rotated as a rigid surface.

At 12 steps, `hero` took 103.46 s of model time, at 8 steps `hero8` took 70.13 s. The front pupil separation spans about 404 pixels, about 0.156 mm/px **if** the distance between pupils is 63 mm. This scale is an assumption. Brightness, anatomy, complexion and light are confounded. Compare `nessa1.jpg` and `pair2.jpg` at native resolution. Repeated cheek texture is conspicuous in the stronger version. Both retain particular creases below the eyes, above the nose and on the forehead.

Pupil alignment and a smooth landmark warp alone gave a misleadingly low fine-band score. An offset of 3–7 image pixels can erase local correspondence. `frequency.py` uses a coarse flow and then a translation of at most 12 px in the middle frequency band, locked per patch before measuring the fine band. Centre the windows on two cheeks, two lower lids, glabella and forehead. At a common pupil separation of 400 pixels, median correlation across those six windows was .841 fine / .933 middle / .933 broad. The 8-step contrast in those bands was .779 / .738 / .898 relative to the 12-step picture. These are related generations sharing the same noise. They do not measure physical pore depth. The middle band participates in the fit. Check shifts hitting the search boundary before interpreting the other scores.

## Whole-person prompts

`volume100.py` and `figure.py` produced front obliques with quite ordinary proportions or a general increase in weight. The first side requests consistently turned the head more than the hips. Increasing guidance to 1.5 with a negative prompt used almost double the time, changed saturation and left the layout nearly unchanged. `anchor100.py` shortened the caption and ran four seeds. At seed 1328, four views fit the frame and look plausible individually, yet the waist height and swimsuit cut vary noticeably. See `sport.jpg`. Locking a seed is insufficient.

`casting.py` tried 1344 × 2112, 8 steps, seed 707. The three obliques took 32.55–32.84 s warm. Their caption variants changed apparent age, bust, waist and thigh fullness together. See `three.jpg`. A has a smaller waist, C is a different overall build. `profile0.jpg` includes a false profile on the right, with both legs staggered and both cups visible. Discard its depth and treat the other two as constraints on approximate profile, not physical measurements. `projection.py` reports projected widths and offsets at an assumed stature of 1.71 m. A bent knee, occluding hand or sloping torso can invalidate them. Check the overlays. The updated brief in `fit100.py` keeps athletic proportions while repeating the volume cues.

## Offline checks

Run from the root with the private receipts present. Planning checks the original graph byte for byte. Sheet and feature writers will reject a changed existing file. These commands do not connect to a provider.

```sh
export THRUM_OFFLINE=1 HF_HUB_OFFLINE=1
p=.venv/bin/python
s=proof/100-cast
for f in volume100 figure shape100 anchor100 profile100 casting fit100; do "$p" "$s/$f.py"; done
for group in portrait figures hairless; do "$p" "$s/drafts100.py" "$group"; done
$p $s/replay.py hero hero8 heroturn heroside --show
$p $s/frequency.py pair2 hero hero8
$p $s/projection.py profile0 right sportside catalogside fitnessside
$p -m unittest tests/test_cast_capture.py tests/test_cast_geometry.py tests/test_sculpt_subject.py
```

## What the clothing should contribute

The practical goal is an editable continuous form under interchangeable outfits. Both image sets use opaque blue swimwear. A deep-V full-cup top and high leg openings leave sternum and thigh visible. A second strapless top and square-cut shorts relocate straps and seams. This two-suit idea was superseded by the request to keep one simple graph and stop rendering. No paired edit was run. An observation in the second image would require a check on the pose and silhouette. A shared blind region stays inferred. Track that status separately from coverage for any final outfit. No unclothed photographic passes, local or remote.

[ETCH-X](https://arxiv.org/abs/2604.08548) separates tightness-aware clothing handling from dense fitting on 3D inputs. [OmniFit](https://arxiv.org/abs/2604.21575) maps observations to dense body landmarks with a separate scale estimate. Both motivate distinguishing outline constraints under thin clothing from trustworthy surface gradients on visible skin. Neither has been evaluated here. We have no calibrated scan, no metric ground truth and no reason to adopt SMPL-X distribution terms just to test that distinction.

A separate follow-up should test how far a moving knee axis, patella and layered tissue support go towards correcting deep flexion. Keep the same skin, pose range, weights and camera for each comparison. Test simple weights, the existing shape correctives, bone kinematics and then tissue support. The current master contains no moving quadriceps or patellar tendon volume. The cause of the residual bend faults has not been isolated.

## Stop point and cost

The revised direct prompt produced two of four requested obliques. `fit0` and `fit1` look leaner, with a much more shaped waist. Repeating the volume words alone did not establish the requested profile. The cropped review `reviewlast.jpg` juxtaposes both with a rear-oblique from the previous test. Do not mix the three as one subject. There is no approved body, H3 pass, derived field, mesh or motion result yet for this character. All subsequent work is wiring only.

At the change of scope, the active controller had already committed to the last Krea batch. Two queued entries (`fit2` and `fit3`) were removed and `sportback` was interrupted. Each has a cancellation record and no image. Explicitly requesting one for replay raises an error. The operator captured the installed node schemas on the A40 and verified deletion. `THRUM_OFFLINE=1 .venv/bin/python proof/100-cast/replay.py --closed` checks 48 Krea files with 1,530.7 s total server model time. Worker lifetime was 2,366.29 s including installation and transfers. At the observed rate, estimated US$0.40241 including temporary disk. No persistent volume, H3 job or external image bill.
