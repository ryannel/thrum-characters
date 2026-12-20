# Orla · First full-body design study

[Original 6,122 × 2,624 sheet](sheet.png) · [Native face crop](front-detail.png) · [Body brief](brief.txt) · [Shared prompt](../../templates/body-turnaround.txt) · [Capture receipt](sheet.json) · [Outline measurements](report.json)

One Nano Banana sheet using the original portrait for identity. The build is art direction for motion tests. The 171 cm design height comes from the recipe. No extra captures, depth, normals or 3D fitting. Hold for visual review.

The four full-length views show a consistent outline and a readable change from waist to hip. At the middle background tolerance the height spread is 0.33%, reflected profile outline overlap is 98.53% and front to back overlap is 96.96%. Similarity can also come from mirroring. This test measures neither independent geometry nor motion. The mouth spans about 82 pixels and the iris centres about 100 pixels. Keep the approved portrait as the close-up reference.

The wrinkle-free requirement failed. The back shows horizontal folds at the waist and upper thighs, a centre seam and hems. Smaller folds appear near the side of the chest and hips. Exclude these from any anatomical interpretation. A future prompt could describe a digital model with an opaque blue, smooth, continuous material assignment over the torso and upper legs. Specify a single subdivision surface with colour boundaries only. Avoid garment construction terms that suggest seams or stretch.

Offline check from repository root

~~~sh
.venv/bin/python scripts/turnaround_evidence.py proof/65-body-study/sheet.png --face
~~~
