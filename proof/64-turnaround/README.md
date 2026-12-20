# 64 · Full-length turnaround A

[Original sheet](body-A.png) · [Exact text prompt](body-A.txt) · [Measurements and source hash](report.json) · [Study design](../../docs/full-character.md)

![Four full-length views generated together](body-A.png)

**Keep as a silhouette study.** This is the image acquisition step for A. There is no 3D fit yet. One text-only ImageGen output, one new fictional adult, no reference images. Automatic approval review blocked sending Mara's portrait and prompt for a paid Nano Banana generation. The [unsubmitted prompt](unsubmitted-mara-prompt.txt) is separate. This result cannot establish likeness to a chosen person, compare providers or validate absolute dimensions.

## What worked

All four views are present in order, front, facing left, back and facing right. Both profiles have their toes and nose pointing the same way within each view. The whole figure fits with clear space between silhouettes. The bun exposes the neck. The sleeveless top and fitted shorts leave shoulders, elbows, knees and ankles readable. The sheet shows natural variation in the hands and skin, with broadly consistent contours.

The 1,881 × 836 sheet gives four heights of 793, 793, 792 and 792 pixels at the middle background tolerance. Top and floor positions each vary by three pixels. After reflecting the opposite camera, centring each figure by its bounding box and aligning soles without scaling, profile silhouette intersection over union is 0.972. Front versus back is 0.875. Across three background tolerances those values stay within 0.002. They measure agreement of the visible outline including fabric, hair and pose. A mirrored duplicate could also score well. These are descriptive readings, not acceptance thresholds.

## What is missing

- The back arm span is 378 pixels versus 369 in front. Hand position and the hem differ. Don't divide the sheet into equal quarters by assumption. Locate each component and solve its camera and pose.
- Wrinkles at the waist, compression from shorts and arms crossing the profile hide the actual torso contour. Fit a separate continuous anatomical mesh beneath a removable fitting outfit. Treat boundaries under fabric as uncertain. Keep a smooth unpadded matte base layer for references. Test a straighter, seam-free top and a three-quarter view for torso coverage.
- The front hair outline to chin spans roughly 107 pixels. Iris centres are about 30 pixels apart and the mouth is about 25 pixels across. These estimates use the cached landmark detector on native pixels. The study cannot resolve eyelid attachment, teeth or lip motion. Lighting under the chin and across the clothing also makes this unsuitable as direct diffuse colour.

## Next comparison

On the same provider, lock the adult design, pose, view order, output dimensions and original inputs. Compare a body-only row with a single generation containing the body row plus larger head views. Reserve a separate close portrait as a likeness check for both. Record actual head and body pixel spans, direction errors, proportions, stable facial features and the rate of unusable panels. Compare against dedicated full-resolution face views before adopting a combined sheet. If it helps identity at the cost of detail, keep the sheet for direction and request native detail only for the regions that need it.

## Repeat the offline check

From the repository root, use a plain background with separated figures and confirm view order visually. Omit the face option when the local landmark model is unavailable.

~~~sh
.venv/bin/python scripts/turnaround_evidence.py proof/64-turnaround/body-A.png --face
.venv/bin/python -m unittest tests/test_turnaround_evidence.py
~~~

The three tests cover spacing and scale, reflection, missing panels and border crops. The analysis reads the sheet without changing the source.
