# Five development assets

## What the current references show

[Front](http://127.0.0.1:5204/references/?batch=development) · [Profile](http://127.0.0.1:5204/references/?batch=development&tab=side) · [Head guides](http://127.0.0.1:5204/references/?batch=development&tab=head)

The faces and ages vary more than the outlines. Four of the five design heights fall within 2 cm. Orla and Mara differ by only 0.1 percentage point through the middle in profile. Arun and Ivar have effectively the same relative front width at both slices. Similar proportions make it easy to miss a garment that only fits one build.

| Asset | Age | Design height | Front at 36% | Profile at 36% | Front at 48% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Orla | 26 | 171 cm | 15.7% | 12.2% | 21.7% |
| Arun | 38 | 171 cm | 18.6% | 15.2% | 20.6% |
| Mara | 29 | 173 cm | 15.9% | 12.1% | 21.3% |
| Ivar | 67 | 184 cm | 18.6% | 14.7% | 20.5% |
| Ren | 36 | 171 cm | 16.2% | 12.5% | 20.9% |

Run `THRUM_OFFLINE=1 .venv/bin/python proof/82-references/silhouettes.py` with the original five sets. Each slice measures the continuous foreground segment crossing the centre, as a percentage of the head-to-sole image height. Take the median of 17 rows centred 36% or 48% down from the crown. Camera, arm overlap and posture can change these widths. They cannot establish circumferences or tissue behaviour.

## Asset proposals for review

Start with Orla. Keep her copper bob, freckles and green eyes. Pair a forest-green, opaque, scoop-neck ribbed tank ending just above the waistband with mid-rise charcoal stretch shorts ending at mid-thigh. Wide straps, a low back, flat seams, a narrow ivory side stripe and a soft waistband. Light contact with the body, no shaping panels or compression. Bare feet. Keep the jacket as a removable layer. The stripe and rib direction make fabric twist easier to see.

| Asset | Proposed build | Additional garment test | Inspect during motion |
| --- | --- | --- | --- |
| Orla | 171 cm, fuller bust and hips, soft abdomen, strong thighs | Open waist-length jacket over the common outfit | On landing and stopping, separate chest and thigh settling from hem movement. Check waistband pressure and underarm contact. |
| Arun | 171 cm, compact, thick neck, broad waist and rounded abdomen | Button-front woven shirt, belted trousers | Sit, lean and stand. Watch abdominal folds, button spacing, belt contact and beard against collar. |
| Mara | 178 cm, muscular shoulders and upper back, defined arms and powerful legs | Fitted long-sleeve zip top, close-fitting leggings | Reach overhead, cross arms and squat. Inspect shoulder volume, elbow and knee creases, zipper drift and hair contact. |
| Ivar | 184 cm, long lean limbs, prominent joints, mature skin and a slight forward shoulder set | High-neck knit, lined coat, stiff boots | Turn, climb a step and sit. Check neck folds, coat against chair, cuffs, ankle clearance and sole contact. |
| Ren | 156 cm, narrow shoulders, shorter reach and smaller hands and feet | Pleated knee-length skirt, loose blouse, low shoes | Grip the same handle, pivot and sit. Check reach, foot sliding, skirt against thighs and chair, and cloth settling. |

These are proposed dimensions for new designs. Existing recipes and technical approvals stay unchanged. The signed full-body image now determines both likeness and build.

## First full-length renders

[Proposed heights](http://127.0.0.1:5204/references/?looks=0fe6e5749e0201f2100e09d9fb25310642cce17d691945bee9b92e8da09657b8) · [Equal heights](http://127.0.0.1:5204/references/?looks=0fe6e5749e0201f2100e09d9fb25310642cce17d691945bee9b92e8da09657b8&tab=fit) · [Portrait above full-body crop](http://127.0.0.1:5204/references/?looks=0fe6e5749e0201f2100e09d9fb25310642cce17d691945bee9b92e8da09657b8&tab=faces)

Each image uses one original portrait and its [visual description](looks/). The 1530 × 2720 outputs have 99–106 pixels between pupils versus 349–474 in the original portraits. These portrait comparisons are design history only. Orla’s brows look heavier and her jaw narrower. Arun and Mara retain their facial proportions well. The coat and pleated skirt give Ivar and Ren distinct outlines. Arun’s abdomen, Mara’s muscularity and Orla’s curves are less pronounced than requested. The proposed heights set the display scale and cannot be verified from these independently framed shots.

## Selected revisions for design review

[Five proposals](http://127.0.0.1:5204/references/?looks=a4edfdf1cf2034747b7db29768c97a360b3249256f316d777dcbb68eea8e8c71) · [Matched body heights](http://127.0.0.1:5204/references/?looks=a4edfdf1cf2034747b7db29768c97a360b3249256f316d777dcbb68eea8e8c71&tab=changes) · [Face and neck](http://127.0.0.1:5204/references/?looks=a4edfdf1cf2034747b7db29768c97a360b3249256f316d777dcbb68eea8e8c71&tab=neck) · [Original portraits](http://127.0.0.1:5204/references/?looks=a4edfdf1cf2034747b7db29768c97a360b3249256f316d777dcbb68eea8e8c71&tab=faces)

Each revision took the original portrait alone. One 2K revision each for Orla, Arun and Mara cost an estimated $0.253. Mara’s broader shoulders, arms and thighs read through the long sleeves and leggings. Keep that version. The first revisions of Orla and Arun changed the silhouette less. A further two 2K calls ($0.165) put the build and fit instructions first and changed the pose instructions, proportions and lens. Multiple variables changed together, so we cannot isolate prompt order. All five revisions used one request each and no retries.

- Orla’s second revision shows wider hips, fuller thighs and a more defined waist. Moving the arms out also exposes the sides. Her chin and cheeks look a little rounder. The pose change limits direct width comparisons.
- Arun’s second revision shows a fuller abdomen, cheeks and neck. His smile, brows, nose and beard remain recognisable. His untucked centre hem obscures part of the belt. The front view cannot establish abdominal depth.
- Mara retains the shape of her eyes, nose and mouth. The high collar conceals the base of her neck. Keep Ivar and Ren’s first proposals.

The numbers in the prompts are design cues. They do not measure weight, circumference or stature. The face and neck view matches eye spacing across full-body crops. Assess the lower face and neck as part of the body design. Changes there can be plausible while changes to feature spacing, expression or skin markings still need review. The crop has about 100 pixels between pupils. It cannot verify individual pores or freckles. Use only the [signed full-body images](http://127.0.0.1:5204/references/?looks=ba54f42e6469e307ffeef474fe2b58e6aeaf8f78484ecc66e3613a9c81d2c1ec) and their derivatives for later captures. Unresolved detail remains inferred.

## Shared comparison

Fit the same tank and shorts pattern to all five before adding different garments. Keep the seam layout and material consistent and record any manual refit. Use a fixed-height chair, step and hand target. Replay the same chair rise, walk, quick stop, overhead reach, quarter turn and return to sitting. Include a small hop and a two-second hold to reveal residual movement.

Compare the animation with secondary motion off, then with tissue motion enabled, then with cloth enabled on the same poses. Inspect body and fabric separately in the viewer. Watch for foot slip, lost joint volume, delayed settling, fabric crossing skin and compression that persists after removing clothing. A still can support design approval only. These motion checks have not run.
