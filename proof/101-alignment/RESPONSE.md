# Which parts of the face move together?

24 December 2026. Start with the [regional matrix](http://127.0.0.1:5301/?study=tissue&case=smile%2Fright45&map=open), [cheek](http://127.0.0.1:5301/?study=tissue&case=smile%2Fright45&region=malar.R) and [brow](http://127.0.0.1:5301/?study=tissue&case=smile%2Ffront&region=brow.R). Development only. The rig changed on the broad face and preserved the authored eye rims, jaw and tongue. `field5` is a useful branch for further experiments. The result still fails release checks.

## Why measure change in several ways?

The [generalized physical face model](https://studios.disneyresearch.com/2024/07/28/learning-a-generalized-physical-face-model-from-data/) explores how deformable face simulation can transfer between people. [Animatomy](https://www.dgp.toronto.edu/projects/animatomy/) connects editable muscle actions and the surface. [MyoFLAME](https://arxiv.org/abs/2612.18467) studies estimating activation with inverse physics. They motivate keeping a shared material frame and evaluating the result on the outside of the face. The [midcheek](https://pubmed.ncbi.nlm.nih.gov/12172155/) has internal structures that constrain motion. A labelled field on its surface cannot establish the activation or force of an individual muscle. We use no code, trained models or data from these projects. We fit a bounded surface correction around an existing performance. Explicit skull, muscle origins, insertions, connective tissue and calibrated stiffness remain model-development tasks.

On the same optical ray compare the *change* in the measured normals to the change on the mesh. Use the same rule for depth, after removing one additive offset measured away from the action. For each visible sample linearise the movement of the tangent plane along the calibrated perspective ray. A perspective-correct interpolation matrix carries a candidate 3D displacement into a scalar optical depth change. Adjacent rays give the derivative of this change. Compare this with the difference of the depth slopes predicted by the normals. A change in the position of a skin mark supplies a separate constraint on tangential motion. Use forward/backward tracks with stable local texture only. All cameras see the same surface. A change must leave the neutral pose and the calibration fixed.

The system solves robust least squares for a smooth displacement interpolated over nearby material points. Edge and stretch penalties connect the visible and hidden sides of nearby tissue. The eyelid rim, oral lining and lip edge have independent contacts. The correction fades before them. The displacement derivative on **each material triangle** is a 2 by 3 matrix in orthonormal coordinates. Project its Frobenius norm onto a ball with radius 0.33, with pins and a 5 mm travel bound, using alternating sparse solves. This bounds the size of the *added deformation*, including shear between measured edges. It does not bound the full expression or certify a valid interior. Verify the evaluated result separately. Each action gains its own editable corrective under the corresponding Detail key.

## Evidence

* `field1` tripped our initial comparison of edited coordinates to final vertices. Existing normal-driven crease modifiers respond to the edit (up to 0.093 mm). The installer now checks the stored key itself and compares the full evaluated stack before saving against the reopened stack. The latter was identical on these four expressions.
* `field2` used one solve without a gradient limit. A second fit (`field3`) reached 12.1 mm travel on one side and compressed a triangle to 21% of its former projected area. The skin visibly dented despite passing all 209 contact checks at both cage and subdivision 2. Compare the private `cheek.png` renders from `blade4`, `field3` and `field5`. `field4` constrained the correction but stopped the local projection after 32 iterations and needed a global scale of 0.71 to restore feasibility.
* `field5` used the same two-pass method for smile, AA, OO and sadness, with a stiffer prior and 175 local projection steps. The additional smile layer reached 4.79 mm. The minimum projected triangle ratio in the same check was 0.66. The three-quarter cheek surface advanced 3.4 mm, versus 1.3 mm before, against the 3.2 mm paired estimate. The frontal cheek advanced 3.1 mm versus the estimated 4.3 mm. On the right brow the frontal turn decreased from about 6.3° to 2.9°, against 3.3°. Central forehead evidence during the smile was weak. The reference has much more local folding at the temple and outer lid than appears in the clay. Test at a different bandwidth. A 3D muscle diagnosis is unwarranted.
* The four-gesture run (`tissue0` vs `tissue5`) contains 20 fitted pairs and two registration rejects. 281 readings improved, 85 regressed, 30 lost coverage, 15 were new, 1,350 were stable and 881 unmeasured. Changes at the chin, low camera and portions of the lower lid still need review. The previous tracker incorrectly called a return to quiet skin a loss of measurement even with strong reversible tracks. It now distinguishes quiet skin with small residual and cycle errors, ambiguous motion that needs inspection, and insufficient tracks. Both report stages were recomputed. Keep old reports in their original comparisons.
* 209 individual controls and transitions passed at both levels 0 and 2. A new combination test found five frames with intersections around closed eyes. See [the compounded motion check](PASSAGE.md). **Do not ship on the basis of the individual controls.**

## Reproduce

Use the [offline environment](README.md), same cache and unused run names. Time on this Mac was 96.61 s for four actions including save and reload, 31.31 and 31.70 s for the paired reports, 17.74 and 123.7 s for the contact sweeps, about 22 s per level-four clay face. $0. [Study inputs](ACQUISITION.md) and their existing restrictions apply. New unit tests exercise the perspective derivative numerically, a known three-camera moving surface, pinning and shear under excessive stretch, low motion and tracking disappearance.

```sh
$p -m unittest tests/test_inspection.py tests/test_surface_response.py
$p $s/response.py blade4 newfield --radius 8.5 --steps 2 --amount .77 --regularity .56 --strain .33 --actions smile aa sad oo
$p $s/expression.py --master blade4 --label newref --actions smile aa sad oo
$p $s/expression.py --master newfield --label newfit --actions smile aa sad oo
$p $s/compare_response.py newref newfit facepair smile/right45
$p $s/history.py publish newdelta newfit --before newref
for level in 0 2
do
  $p proof/100-cast/articulation100.py --label newfield --level "$level" --extra
done
$p proof/100-cast/take_pose100.py --label newfield --state smile --tag cheek --part face --yaw -29 --pitch 0 --light 49 --level 4 --size 858 --samples 18
```

Historical ablations with the same source and smile only used default parameters plus `--strain 0` for `field2`. Use `--radius 7.5 --steps 2 --amount .77 --regularity .4 --strain 0` for `field3`, or `--strain .33 --settling 32` with those same radius, steps, amount and regularity settings for `field4`. The guard has a nonzero default in the script. Keep the constrained and unconstrained versions separate. A frozen transfer test requires a separate identity and camera calibration.
