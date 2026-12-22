# Which folds need more triangles?

[Face](http://127.0.0.1:5204/sculpt/?walk=0e890f598322922e55579aa5ce186798672fddae4487f8041df126b8e4695557&run=split&mode=clay&before=1&versus=fixed&region=head&x=0.001776&y=-0.394886&z=6.5) · [Finger and body control](http://127.0.0.1:5204/sculpt/?walk=0e890f598322922e55579aa5ce186798672fddae4487f8041df126b8e4695557&run=split&mode=clay&before=1&versus=body&light=35&region=hand0&x=-0.38059&y=-0.07937&z=38) · [Effect of subdivision](http://127.0.0.1:5204/sculpt/?walk=0e890f598322922e55579aa5ce186798672fddae4487f8041df126b8e4695557&run=split&mode=clay&before=1&versus=local&light=35&region=hand0&x=-0.38059&y=-0.07937&z=38) · [Normal map](http://127.0.0.1:5204/sculpt/?walk=0e890f598322922e55579aa5ce186798672fddae4487f8041df126b8e4695557&run=split&mode=normal&source=normal&crop=1&region=hand0&x=-0.38059&y=-0.07937&z=38) · [Lower eyelid](http://127.0.0.1:5204/sculpt/?walk=0e890f598322922e55579aa5ce186798672fddae4487f8041df126b8e4695557&run=split&mode=clay&before=1&versus=local&light=35&region=head&x=-0.0250355&y=-0.397017&z=23) · [Foot](http://127.0.0.1:5204/sculpt/?walk=0e890f598322922e55579aa5ce186798672fddae4487f8041df126b8e4695557&run=split&mode=clay&before=1&versus=fixed&region=foot0&x=0.219&y=0.454&z=18) · [Both limits](http://127.0.0.1:5204/sculpt/?walk=0e890f598322922e55579aa5ce186798672fddae4487f8041df126b8e4695557&run=split&qa=345a211f8cba06e414f347bba7307601f40b57f9f371a44e4972cdea15fe5149&mode=errors&err=both&band=0&before=1&versus=follow&region=head&x=0.001776&y=-0.394886&z=6.5) · [Measurements](http://127.0.0.1:5204/sculpt/?walk=0e890f598322922e55579aa5ce186798672fddae4487f8041df126b8e4695557&run=split&qa=345a211f8cba06e414f347bba7307601f40b57f9f371a44e4972cdea15fe5149&mode=clay&panel=quality&band=0&region=head&x=0.001776&y=-0.394886&z=6.5)

**Keep Fixed outline as the control.** Finer folds tests where the geometry runs out of resolution. It improves some features. It also brings back dents at dark marks on the face. Keep the first view open. The only exposure here is Revised, a saved 5,632 × 8,448 covered front. No generation, paid compute or map changes.

## Hold the boundary fixed

[Traced fold](JAW.md) and [Bounded depth](TURNS.md) have corresponding vertex indices. The latter moved four native silhouette decisions after export. [Fixed outline](h3_edge_detail.py) keeps the former's triangles, including one transition diagonal where the two meshes differ. It restores the former's exact positions at all 12,586 open-edge vertices and transfers the latter's depth fit to the interior. A smooth weight reaches one at a distance of 15 chart samples from the nearest boundary vertex. The original measurements remain on their rays.

**Local planes** fits the directions of the actual triangles in the five registered windows. The [solver](../../pipeline/depth/integration/pinned.py) eliminates fixed coordinates from the linear system and distributes depth confidence by projected area. Keep the jaw connector out of this edit. Corrections can approach 0.75 mm. Use a 1.6 mm integration length on the hands and 2.5 mm elsewhere. The head target uses 80% tight direction and 20% denser whole-frame direction. The hands use the tight direction. The feet mix 60% tight, 15% dense and 25% original. These are development choices.

**Finer folds** repeats that fit with extra edge midpoints near second differences of the tight direction above 1.1° equivalent at two samples. The test only places triangles. A new point carries zero measured support. Reopening the GLBs verifies identical boundary coordinates, all 47,579,136 silhouette decisions unchanged from Traced fold and at least 8.89 mm separation across the inferred chin connector.

| Reopened GLB | Vertices | Original depth ≤1 mm and normal ≤5° | Both depths and normal | Lower right lid | Median signed relief at 26 spots |
| --- | ---: | ---: | ---: | ---: | ---: |
| Traced fold | 1,228,197 | 64.99% | 59.54% | 34.36° | +0.04 µm |
| Fixed outline | 1,228,197 | 66.27% | 62.20% | 41.96° | −0.06 µm |
| Local planes | 1,228,197 | 66.32% | 62.24% | 40.62° | −5.68 µm |
| Finer folds | 1,553,530 | 66.34% | 62.25% | 38.15° | −5.80 µm |

Keep all 624,446 original rays in these fractions. The 555 omitted floor measurements still fail. The wider head predicts 37.01° at that lid. On 148,309 wider head samples Finer folds passes 5° at 9,503 before and 105,940 after the same 9.67° alignment. The longer chord cosine improves from 0.942 to 0.954 against Fixed outline. Both local passes cut dents at 24 of 26 dark forehead spots. Their correlation with pigment is a warning. A tighter map can introduce false detail even when several scores improve.

## Read the knuckle in the mesh

Use **Quality → Knuckle folds**. The [audit](h3_edge_audit.py) picks four lines on Hand A from colour alone. In each column use the darkest local centre relative to samples four rows either side, within five rows of the listed trace. Compare vertical normal component changes between −4 and +4 native pixels and subtract half the change between −8 and +8. A linear trend cancels. Take the median across each line. These are small-angle equivalents in degrees. They measure a signed response, without establishing an anatomical angle or depth.

| Field or geometry | Line 1 | Line 2 | Line 3 | Other finger |
| --- | ---: | ---: | ---: | ---: |
| Whole frame | 0.00 | 0.01 | 0.00 | −0.05 |
| Tight crop | 2.68 | 2.87 | 1.31 | 0.54 |
| Wider crop, raw | 2.32 | 2.89 | 1.05 | 0.10 |
| Fixed outline | 1.75 | 2.57 | 1.66 | 0.74 |
| Local planes | 1.74 | 2.80 | 1.47 | 0.65 |
| Finer folds | 2.55 | 2.67 | 1.11 | 1.07 |

At the first two traces displaced by 47 rows, Finer folds gives −0.16 and −0.04. Line 1 and line 3 benefit most from more triangles. Line 2 is already close. The other finger becomes less convincing, especially against the wider crop. The audit includes a second spacing and displaced samples. These selected probes explain development behaviour. Every prediction uses the same exposure.

## Offline replay

Start with the [repeat depth study](TURNS.md). Compare the [mesh measurements](edge-fit.json) and [post-export checks](edge-checks.json) against the committed registration. Omit `--check` to write fresh summaries to the ignored cache. The [shared viewer pin](edge-study.json) includes the two-depth comparison.

```sh
THRUM_OFFLINE=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python proof/83-body/h3_edge_review.py --check
THRUM_OFFLINE=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python proof/83-body/h3_edge_audit.py --check
```
