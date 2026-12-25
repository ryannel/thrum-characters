# A moving eye in a reopened Blender master

25 December 2026. **The pupil stays visible farther round the side of the eye.** The lateral view now shows depth and a moving highlight. A dark line remains at the inner corner and the iris is a grey placeholder. In the fixed-camera [photographic test](README.md#photo-test), correcting refraction improved area on average but slightly worsened neutral position. [Recalibrating from the pupil](REFLECTIONS.md) did little for dental prediction. The result here demonstrates motion and mechanics. Neither a likeness approval nor a portable material has been established.

## Assembly

[Build the layer](master105.py) on the [experimental lip master](../103-mouth/README.md) with its original registration. Do not copy the unconstrained neutral field or its trial camera into the rig. The editable `Optical surface` shape on each globe changes the existing vertices. The measured dome from the [optical study](README.md) determines the extent and lift of a separate `Corneal support` Geometry Nodes modifier on skin. It reads two live poles per eye in the skin object's space. A coarse cage triggers the wider plateau. `Travel` is an editable scale on the correction. Revalidate after changing its value or re-sculpting the dome.

[Install the chamber](chamber105.py) with a second optical interface, an iris disc with a rim, a recessed stop and dark cup on each original eye bone. Cycles solves the view ray at both interfaces. Direct shadow rays pass through glass, so this is unsuitable for judging transmitted shadows or caustics. The hidden rigid pieces are not independent collision surfaces. The attachment error test below checks their transforms.

Use [the relight setup](light105.py) or enable both `Chamber EyeLeft` and `Chamber EyeRight` when calling older render scripts that hide auxiliary meshes. Original material IDs still identify the surface of the **globe** for contact and lid visibility. Counting the old `Pupil relief` triangles measures the outer patch which used to depict the pupil. Use the [entrance pupil](../../pipeline/inspection/entrance_pupil.py) or a ray-traced render to judge the visible aperture.

## Inspection

* Reopened both masters, checked opposite lights, the near and far eyes, a 73° view, smile, turns, partial and full blink and a low view at levels 2 and 3. Watched the moving camera and light across the full 130-frame facial take at 24 fps. Inspected the decoded pairs and compared every side to the individual Cycles renders. Worst frame mean absolute difference was 1.70 out of 255. Maximum recorded attachment error was 0.000118 mm.
* On the new master, crossed eight actions with seven gaze directions at ten blink fractions and eight larger gaze directions at five fractions, for each of levels 0, 1 and 2. All 2,640 samples passed both tessellation checks. No visible opening remained in the frontal closure samples. Maximum globe rotation residual was 0.000237 mm.
* The complete face check still **fails**. Across five resolutions all 650 evaluated frames passed. One of 645 straight interpolations intersects the right lip and upper gum on the coarse cage between zero-based frames 55 and 56. This also happens on `slip3` before changing the eyes. It does not happen on `travel1` in the same interval. [Subframe probe](../106-articulation/trajectory106.py) distinguishes the rig path from sampled linear interpolation. These are geometry checks, not a decoded engine export.

## Offline replay

Start with the environment in [the optics study](README.md#reproduce). Retain the [casting restrictions](../100-cast/README.md#rights). All work used existing local inputs with no paid calls or rentals. Output files stay in `.cache/sculpt98/nessa`, `.cache/review105` and `.cache/review101`. Supply unused labels for a new build, or run the last command with a fresh audit label on the existing local files.

```sh
$p $s/master105.py slip3 corneas1
$p $s/master105.py slip3 corneas2 --interior
$p $s/light105.py relit1 --poses front near side --samples 12 --pixels 486
$p $s/light105.py relit2 --poses smile turn blink seal low --side Left --level 3 --samples 16 --pixels 464
$p $s/film105.py eyeclip1
for level in 0 1 2
do
  $p $a/gaze_matrix.py corneas2 "polegaze$level" --level "$level"
  $p $a/gaze_matrix.py corneas2 "polegaze$((level + 4))" --level "$level" --extreme
done
$p $a/intervals.py corneas2 clear105a --levels 0 1 2 3 4 --gate  # expected exit 2
$p $a/intervals.py slip3 compare105s --levels 0 --start 49 --end 64
$p $a/intervals.py travel1 compare105t --levels 0 --start 49 --end 64
$p $s/audit105.py actual1 --gate  # expected exit 2
```

The two builds took 5.81 and 6.57 s. Lighting took 28.68 and 75.88 s, the movie 927.29 s. Ordinary and extreme gaze by level took 40.26 and 31.47 s, 126.40 and 83.97 s, 281.61 and 162.01 s. The full motion sweep took 1,440.68 s, the two short comparisons 7.30 and 6.70 s. Auditing the hashes, controls, coverage, timings, image decode and failures took 0.86 s.
