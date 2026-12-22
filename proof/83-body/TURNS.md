# Which folds recur across scales?

[Compare the face](http://127.0.0.1:5204/sculpt/?walk=1e31e6e3caffade8f10d3a399d09ecbd0b45c817a6b6df79614b38e76cceea23&run=bounded&before=1&versus=follow&mode=clay&region=head&x=0.001776&y=-0.394886&z=6.5) · [Left eyelid](http://127.0.0.1:5204/sculpt/?walk=1e31e6e3caffade8f10d3a399d09ecbd0b45c817a6b6df79614b38e76cceea23&run=bounded&before=1&versus=follow&mode=clay&region=head&x=-0.0250355&y=-0.397017&z=23) · [Lip line](http://127.0.0.1:5204/sculpt/?walk=1e31e6e3caffade8f10d3a399d09ecbd0b45c817a6b6df79614b38e76cceea23&run=bends&before=1&versus=midpoints&mode=clay&region=head&x=0.001&y=-0.3585&z=22) · [Two depths](http://127.0.0.1:5204/sculpt/?walk=1e31e6e3caffade8f10d3a399d09ecbd0b45c817a6b6df79614b38e76cceea23&run=bounded&qa=9d53d3e4a567703d4b8bbc27c3154ff26ccd7495d8be285062ea9541b715c4ee&mode=errors&err=pair&band=0&before=1&versus=follow&region=head&x=0.001776&y=-0.394886&z=6.5) · [Scores](http://127.0.0.1:5204/sculpt/?walk=1e31e6e3caffade8f10d3a399d09ecbd0b45c817a6b6df79614b38e76cceea23&run=bounded&qa=9d53d3e4a567703d4b8bbc27c3154ff26ccd7495d8be285062ea9541b715c4ee&mode=clay&panel=quality&band=0&region=head&x=0.001776&y=-0.394886&z=6.5)

Use **Bounded depth** as a working comparison. Leave the first view unlocked. All trials use the same Revised front. No added exposure, provider, GPU job or image edit.

## A sampling error on the diagonal

The head script subdivides an actual triangle at each edge midpoint. Earlier detail passes calculated an edit from a bilinear interpolation. On the diagonal, the interpolation included the other two corners. Their difference remained on top of the requested height. **Edge midpoints** [starts the correction on the same triangle](../../pipeline/depth/integration/turns.py) and checks the starting height against the mesh at every affected vertex. At 26 fixed colour spots on the forehead, median absolute departure from a local quadratic drops from 0.30 to 0.10 µm. Each lid turn moves by less than 0.07°. That small relief is particularly sensitive to interpolation.

## Choosing the direction to follow

**Shared turns** compares the signed change of normal across each axis in the 1,536-row whole frame and in a registered tight window. A turn must exist in both and bend the same way. On the half-step grid, compare the endpoints three samples away. The confidence rises between 5° and 15° of approximate combined change, and between 0.4 and 0.9 cosine. Only an unbroken measured neighbourhood can confirm a bend. A local maximum propagates confidence to its sides. All normal and depth samples stay on their original rays.

The [screened integration](h3_confirmed_detail.py) follows stronger evidence over 4.5 mm and stays closer to depth elsewhere at 2 mm. Keep a 3 mm soft limit on the local correction. The tight normal can reclaim up to 85% of the difference from the earlier angle gate. Absolute slopes across a window can disagree even when the change at a fold is repeatable. The wider crop is opened only for evaluation. Seeing results from earlier experiments makes this a development check.

**Bounded depth** uses the same turn procedure with a revised [depth anchor](h3_confirmed_review.py). The original depth can move the repeated mean by up to 0.9 stamp samples, about 0.81 mm, in the interior. Only the difference between measurements is estimated over a decoder cycle. Within four samples of missing evidence the earlier rule remains. At 12 samples inside, the range penalty reaches full strength on forward-facing regions.

| Reopened GLB | Normal ≤5° | Original depth ≤1 mm and normal ≤5° | Both depths and normal | Lower left lid | Face change cosine, 4 pixels | 12 pixels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Traced fold](JAW.md) | 93.76% | 64.99% | 59.54% | 21.41° | 0.798 | 0.901 |
| Edge midpoints | 93.95% | 65.07% | 59.57% | 21.48° | 0.803 | 0.903 |
| Shared turns | 93.60% | 64.90% | 59.47% | 24.28° | 0.913 | 0.943 |
| Bounded depth | 92.80% | 66.25% | 62.19% | 24.29° | 0.911 | 0.942 |

The first three columns keep all 624,446 original rays including the 555 missing measurements. The last two measure changes in surface direction against a wider head prediction on the same 114,061 centres. With Bounded depth their relative amplitudes are 0.876 and 0.911. In absolute orientation only 6.62% of the wider head agrees within 5° before the fixed 9.67° alignment and 70.15% after it. Traced fold had 6.94% and 72.04%. More repeatable changes do not guarantee the right absolute shape.

### Where does a sharper result disagree?

On the visible surface, errors above 25° against the original map rise from 261 with Traced fold to 682 with Bounded depth. To isolate the direction edit, compare Edge midpoints with Shared turns. Look only at points that newly crossed 25°. These regions were selected after inspection. The numbers are explanatory, separate from the held crop checks.

| Region | Points | Median error to aligned wider prediction before | After |
| --- | ---: | ---: | ---: |
| Eyes | 72 | 12.94° | 6.72° |
| Mouth | 105 | 44.48° | 11.47° |
| Hand A | 32 | 21.83° | 26.03° |
| Hand B | 14 | 10.16° | 11.86° |
| Foot A | 78 | 39.80° | 20.01° |
| Foot B | 81 | 25.14° | 17.38° |

The mouth and lid deserve more weight than the full frame alone suggests. The new hand errors need investigation. The lower right lid reaches 41.96° against 37.01° in the wider prediction. No observation establishes pore relief or the anatomy behind a cover. The same 574 jaw vertices still have no measured support.

[Hand errors](http://127.0.0.1:5204/sculpt/?walk=1e31e6e3caffade8f10d3a399d09ecbd0b45c817a6b6df79614b38e76cceea23&run=bounded&qa=9d53d3e4a567703d4b8bbc27c3154ff26ccd7495d8be285062ea9541b715c4ee&mode=errors&err=both&band=0&region=hand1&x=0.3974&y=-0.09&z=7) · [Toe comparison](http://127.0.0.1:5204/sculpt/?walk=1e31e6e3caffade8f10d3a399d09ecbd0b45c817a6b6df79614b38e76cceea23&run=bounded&before=1&versus=follow&mode=clay&region=foot0&x=0.219&y=0.454&z=18). All four models have the same topology counts, evidence weights and outline on the scoring grid. At native resolution Edge midpoints changes two silhouette decisions and the other two change four of 47,579,136. Maximum projected coordinate change stays under 0.0007 source pixels. Bounded depth switches the diagonal on one transition quad. Exact boundary preservation remains open.

## What is the depth ceiling?

Use **Quality → Repeat depth check → Compare depth readings**. Red means the original and the repeated mean are more than twice the selected tolerance apart. No height can match both. Gold marks another miss where the intervals still overlap. Teal passes both. Blue marks missing surface. Mark a pixel and copy the link to reproduce its two error bands.

At 1 mm there are 80,887 incompatible measurements among the 623,891 visible ones. Even ignoring the normals, at most 543,004 of 624,446 can pass both on this outline. Bounded depth passes 402,193. At 5 mm only 208 visible readings conflict. Passing a looser test cannot qualify the first view.

The original reading contributes to the four-offset mean. [Compare two disjoint pairs](h3_depth_pairs.py) as well. Undo integer shifts 0 and 2, and 1 and 3. Register each pair to the original with one scale and origin on alternating 48-pixel blocks. On the remaining 55,183 interior samples of the original 682 × 1,023 grid, a single reading agrees with the odd pair at 1 mm on 54.39%. The two pairs agree on 93.72%. This varies from 99.21% at the torso to 17.70% at the feet. On the doubled chart using a different margin, 259,095 probes give 55.48% and 91.57%. These measure sensitivity to sample alignment, not absolute accuracy.

## Offline replay

Start with the same private inputs as [Traced fold](JAW.md). The first command checks the three GLBs plus five controls. The second checks the independent comparisons and seals both maps for the viewer. Omit `--check` to write fresh summaries under the ignored cache. The [reported measurements](confirmed-fit.json) and [consistency checks](confirmed-checks.json) contain no raw maps.

```sh
THRUM_OFFLINE=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python proof/83-body/h3_confirmed_review.py --check
THRUM_OFFLINE=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python proof/83-body/h3_confirmed_checks.py --check
THRUM_OFFLINE=1 .venv/bin/python -m unittest tests/test_body_turns.py
```
