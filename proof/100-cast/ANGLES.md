# Nessa · observing motion from several cameras

24 December 2026. Private, synthetic, adult development subject. Continue from [Acting](ACTING.md) and [Camera fit](CAMERA_FIT.md). Generated photographs are uncertain observations. Preserve the same rest skull, eyes and teeth across all gestures. No motion photographs of Sanaa or Lev are involved.

## Acquisition and split

Use the approved clear frontal portrait and already selected neutral bearings. Each new frontal expression takes one source. Each rotation takes the neutral picture for that bearing and the frontal expression. Keep a separate prompt and hash for every call. The planner in `rotation_set.py` has no network operations. It will refuse to replace a submitted render. The separate, deliberately online lease controller is only for new captures. See [the study](README.md) for terms and receipts. Originals and observations are private and ignored.

* Reserve the old left three-quarter smile and frown, and the old right-side AA and OO, for regression. They have been seen. The other actions reserve a left three-quarter image each. The registration API separates fit and check on read and write, even with an explicit subset. A new camera on Nessa tests a new view. Only a new person tests character transfer.
* Calibrate the lenses once at rest. The registered poses use static skull features and independent profile texture. Keep the movement of the visible features relative to their own neutral capture, discounting the camera error shared between them. Read profiles as visible surfaces. The far eye and hidden corner are unreliable landmarks.
* Reject a camera whose orientation changes beyond the rigid registration limits. The attempted high-angle smile and AA both rotated away from the neutral pose. Preserve their failure records and stop requesting that bearing for other actions. The close F/V image also failed visually. Lower teeth were exposed with the tongue against one side, with no labiodental contact. The sunlit squint changed illumination and lifted the mouth corners. Treat it as a mixed gesture and distrust its shading.

## Baseline and replay

From the repository root with the approved private captures restored and the prior master built. Run in a new study cache if preserving intermediate files. All commands below are offline.

```sh
export THRUM_OFFLINE=1 THRUM_SCULPT_SET=nessa PYTHONPATH=proof/100-cast:proof/83-body:proof/98-sculpt:pipeline
p=.venv/bin/python
s=proof/100-cast
$p $s/face_angles.py --label angles --calibrate
$p $s/face_angles.py --actions smile aa
$p $s/lens_room.py --label room1 --action smile --masters fold9 --level 2
$p $s/lens_room.py --label room1 --action aa --masters fold9 --level 2
$p -m unittest tests/test_cast_camera_split.py
```

Inspect `.cache/sculpt98/nessa/room1/smile_mouth.jpg` at native size. The head-on framing hides a major depth error. From either side almost none of the upper incisors are visible. From below there is a large expanse of smooth gum. The cheeks above the smile are too quiet and the eyelid margins look thin. In `aa_mouth.jpg`, the tongue floats high in the back of the mouth and almost disappears at both three-quarter angles. The lower teeth have too little support from the lip. The registration for one image takes approximately 0.2–0.9 s locally. The first 17 renders on the third Canadian worker took 953 s of model time including warmup, with receipt and upload overhead additional. Track spend once per lease.
