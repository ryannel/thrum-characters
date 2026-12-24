# Nessa · moving lips against one set of teeth

24 December 2026. Development only, neutral clay. [Frontal acting baseline](ACTING.md) and [registered observations](ANGLES.md) are prerequisites. See [the full vision](../../vision.md). No user or holdout photos left the local archive for these tests.

## Why this test

The frontal-only fit passed a collision sweep yet both smile profiles lost all upper incisors. The arch also nearly vanished when viewed from below. The [empirical jaw model](https://studios.disneyresearch.com/2018/07/30/an-empirical-rig-for-jaw-animation/) couples jaw rotation and translation. [Disney's corrective lip work](https://studios.disneyresearch.com/2016/11/11/corrective-3d-reconstruction-of-lips-from-monocular-video/) separates the mobile lip margin from other facial landmarks. Both ideas inform the experiment here. No trained jaw model, scanned teeth, proprietary topology or third-party code from either paper was imported. Dental generation still uses our procedural 28-crown prior and inferred gum volume with the template tongue.

## Fit and failures

* The new frontal bite and smile give 8.25 and 8.50 mm mean central incisor width using enamel valleys. The working mm scale comes from the calibrated portrait, so these are model-space estimates. The teeth visible in the left and right smile silhouettes suggest a 7.94 and 9.79 mm advance. The independent left bite gives a third measurement. Joint median forward change of the upper leading surface was 8.00 mm. Retain the old right-side AA and OO and left three-quarter smile and sad images outside fitting.
* The new arch uses a common spatial change at rest. The proportions, orientation and position of both rows are then fixed for animation. Midline lower/upper occlusion is inherited from the procedural mesh. The back teeth and unseen dimensions are priors. On the closed pose, translation alone by 6 mm created 108 gum to skin triangle pairs. Contacts in six out of eight sampled gestures. The unhoused `arch2` version failed 46 of 50 mouth states. Triangle pairs measure intersections, not their anatomical severity.
* `wall1` tried a single hidden cheek offset. `wall2` tried to solve conflicting poses with the same offset and flipped four triangles on the cage. Reject. `wall3` on the two-profile `arch1` was the diagnostic in `archa`, retained for the first relit comparison only. The profile now exposed the upper incisors. The gap between rows was still dark, and the lip roll cut into the incisors.
* `wall4` uses the arch fitted to three profile observations. The lining solver moves only the internal UV island and its shared boundary, approximating unilateral pressure from the rigid teeth, retaining tissue thickness and oriented area. It checks the cage and the limit operator. Rest and four posed actions passed. Ten controls or mixtures still cut through, including 985 triangle pairs at the upper roll.
* `elastic1` fits a compact spatial field where the lip contacts enamel or gum in each posed frame. It carries both sides of the lip together over rigid contact. Project into editable controls, evaluate their combinations and correct remaining deficits. The first pass missed two mixtures. The second cleared them. Blender readback on `archb` passed the 50 supported mouth states at levels 0 through 2. `occlusion100` also prints negative controls that intentionally apply a residual by itself. Those still fail. Always combine each residual with its full control recipe.
* A wider sweep added partial sliders and transitions. On the old `fold9` cage, 3 of 152 failed, including upper/lower overlap during protrusion. On `archb`, 5 of 152 failed, including new lip catches during sideways motion. At levels 1 and 2, the forward slide still cut the teeth through each other. Passing the endpoints missed those failures.
* `slide100` searches a one-parameter arc in the existing skeletal hinge and glide system with 23 intermediate samples. It preserves endpoints. It finds a peak extra opening of 0.01824 in normalized units on forward travel and 0.00456 on lateral travel, including a safety factor after checking the sampled path again. The same driven value reaches the body, jaw rotation, jaw translation and tongue. Two passive corrections, up to 0.72 mm and 0.55 mm, follow left and right lip travel over the canines. This is a geometric clearance model. Joint paths were not measured in a living subject.
* `archc` is the first reopened result. All 152 sampled controls, mixtures and intermediate weights cleared the facial intersection test at each of levels 0, 1 and 2 in 12.47, 45.91 and 84.68 s. Upper arch motion relative to the skull was zero. Maximum lower arch error relative to the jaw transform was 0.00030 mm. These checks are in head-local space and the triangular contact test exempts native crown to gum seating. It cannot certify continuous trajectories between samples. No holdout claim.

## Offline replay

Every output label designates a fresh study directory. Reuse an existing verified readback where available. Select a separate cache for a clean run. Input masters, observations and intermediate arrays remain private.

```sh
export THRUM_OFFLINE=1 THRUM_SCULPT_SET=nessa PYTHONPATH=proof/100-cast:proof/83-body:proof/98-sculpt:pipeline
p=.venv/bin/python
s=proof/100-cast
$p $s/face_angles.py --actions bite
for l in 0 1 2
do
  $p $s/occlusion100.py --master fold9 --label sockets1 --level "$l"
done
$p $s/jaw_section.py --label buccal1 --sources sockets1 --level 2
$p $s/arch100.py --label arch2 --profiles smile bite
$p $s/buccal100.py --arch arch2 --label wall4 --margin .46 --trace --steps 7 --states rest jaw pose_smile pose_aa pose_oo pose_sad jawForward seal wide
$p $s/support100.py --label elastic1 --wall wall4
$p $s/install_arch.py --wall wall4 --label archb --correct elastic1
$p $s/occlusion100.py --master archb --label sockets2 --level 0
$p $s/slide100.py --label archc
for l in 0 1 2
do
  $p $s/articulation100.py --label archc --level "$l" --extra
done
$p -m unittest tests/test_cast_arch.py
```

Open `.cache/sculpt98/nessa/review/buccal1.jpg`, `wall4/section.jpg`, `roomarcha/smile_mouth.jpg`, `roomarchb/aa_mouth.jpg` and `archc/Nessa.blend`. The latter two masters have the same appearance at the named smile and AA keys. Angled clay inspection still shows insufficient corner travel, a dark gap in the smile, undersupported tongue and too little cheek lift. No commercial clearance from this result. The new references are part of the third study lease. The fit, save, reopen and tests ran locally for zero incremental provider cost.

Continue with [tongue volume and guided extension](LINGUAL.md).
