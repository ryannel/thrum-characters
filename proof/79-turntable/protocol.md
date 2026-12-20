# Fixed camera, rotating head

The question is whether one portrait produces a stable set of views when the camera stays put and the entire head and neck rotate together.

The [pilot](pilot.txt) requested 85° forward and 80° backward. The underside showed both eyes and forehead. Seven cells failed the light meter. The [revision](../../templates/head-turntable.txt) asks for two full quarter turns from front and starts with the unlit pigment instruction. Test it first with Orla and then with Arun. Keep the revision unchanged across the three subsequent paired seeds, including any failures. Each request is independent and uses only the chosen front portrait. The same seed value on two requests does not guarantee identical internal sampling.

## What counts

* Inspect order, repeats, neck cut, apparent identity, gaze, shadows, scalp visibility and whether the edges of the jaw bound a continuous chin-to-throat surface. The two steep views must expose the requested surfaces even when most of the face disappears.
* Keep the existing lighting and separation checks. No failed colour sheet proceeds to maps. No map requests in this experiment.
* Compare the same 22 frontal landmarks with each portrait after iris alignment. Record drift on obliques where detectable. Compare the eight estimated azimuths and step sizes with an ideal 45° ring. Report tilt, front sampling scale, upper and lower angles and visible surface gain against the ring. The existing head is used only after capture as a common ruler. Angle estimates inherit any error in that ruler, especially at the back. Surface gain measures potential visibility, not usable depth.
* Each view gives a projected width. Measure the largest connected silhouette from left to right at 1 mm steps below its top, using just the front pupil scale for the entire sheet. Record each row and report all-pairs absolute differences over common support. Report missing rows and image-edge contact separately. The widths include visible ears, facial hair and neck. They are sensitive to scale, pose and segmentation. A profile width also includes the back of the skull, so it cannot identify projection on its own.
* Preserve individual results, range and worst case. The three fresh seeds are a test of repeatability, not an estimate of success on the general population. Compare with the earlier camera-orbit request on the same portrait as a single reference point. It lacks matched repeats, so there is no controlled estimate of reduced variance.

## Hybrid comparison

Use the [hybrid prompt](../../templates/head-turntable-hybrid.txt) on the same seeds and portraits. It retains the full albedo instruction. Specify how the nose occludes the far eye on the diagonals. Rotate the turntable only for the eight level views. Two vertical cameras cover the crown and underside. The experiment compares the combined wording. It cannot isolate the effect of just one of these changes.

Report absolute deviation from the requested yaw, spread at the same stop across fresh seeds, width differences, colour flags and both steep views separately. For pose, report the existing contour fit as well as independent face landmark estimates where available. Do not select a different fit per method to improve scores. In particular, the underside with seed 2801 on the fixed Arun turntable has conflicting fits. The entire underside is a hard target because the chin must hide the face. Check that visually even if estimated pitch looks good.
