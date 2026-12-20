# Which outline can the sculpt follow?

[Arun in the viewer](http://127.0.0.1:5204/work/arun~clean/?view=left45&normals=&surface=mesh) · [Lev in profile](http://127.0.0.1:5204/work/lev~clean/?view=left&normals=&surface=mesh)

## What changes during the fit

[Arun’s complete sequence](arun-steps160.csv) compares actual saved surfaces in each native view with a fixed set of vertical sections through visible depth steps. A positive offset means the visible part extends past the source, a negative one that it ends too early. The largest unexpected movement on the lower edge seen by the left three-quarter camera occurs when the left profile joins. Its median moves from +0.12 mm to −2.39 mm. In the profile itself the discrepancy falls from +4.73 mm to +1.56 mm. Values are model-scale estimates with 62.5 mm between the pupils. The windows are for diagnosis only. The solver receives no named regions, corresponding ear coordinates or case-dependent weights.

[Tracing step five](arun-trace174.csv) separates the operations behind that result. The first conversion to a solid loses height. Contour fitting recovers some. A second resampling and the following deformation lose it again. The final stored result was reproduced to within 0.000044 mm. [Before and after both resamplings](arun-remesh175.csv) shows why a local improvement is insufficient. Constraining the new edge to the span allowed by both the original and the measured pixel pairs reduced 3,733 missing pixels to 3,422 in one three-quarter window. In the second full ten-camera reduced-resolution check, coverage increased by 4,588 pixels, spill increased by 1,449 pixels and 3,055 fewer pixels agreed in depth. The corresponding [full export](../checks/runs/holdout/test176/arun.csv) does not solve the truncation.

## What the sources alone can agree on

A pixel defines a ray. Accepting any point along that ray still requires it to project inside all other silhouettes. The [width test](../width_support.py) first intersects cones of convex supports of whole pixel squares, then traverses the actual binary pixels along the remaining segment. It allows up to four pupil spans of travel in **both** directions from the measured sample. A witness requires a nonzero interval. No mesh or inferred cap is used to decide feasibility. The source mask, camera and crop remain fixed. The following diagnostic deliberately expands each receiving silhouette by a square radius of 0.025 pupil span rounded up in pixels, about 1.6 mm. Native unexpanded results are in the same CSVs. This allowance never enters evaluation.

| Case and sample | Rays | No interval | Needs more than the depth tolerance | Feasible within range |
|---|---:|---:|---:|---:|
| [Arun](arun-width181.csv), lower side edge from profile | 230 | 0 | 0 | 230 |
| Arun, same area facing left rear | 174 | 0 | 79 | 95 |
| Arun, same area from back | 181 | 140 | 13 | 28 |
| [Lev](lev-width181.csv), lower side edge from profile | 251 | 0 | 32 | 219 |
| Lev, same area facing left rear | 192 | 0 | 120 | 72 |
| Lev, same area from back | 231 | 185 | 2 | 44 |
| Arun, lower cut from front | 1,159 | 1,120 | 23 | 16 |
| Arun, lower cut from back | 1,177 | 30 | 1,147 | 0 |
| Lev, lower cut from front | 1,243 | 1,243 | 0 | 0 |
| Lev, lower cut from back | 1,236 | 247 | 989 | 0 |

The [range test](../range_support.py) also checks depth ordering. A point behind a nearer measured surface may be hidden. A point clearly in front of it conflicts. Even with the position allowance, all 174 of [Arun’s left rear samples](arun-range172.csv) conflict with left profile measurements when both depths must stay within tolerance. The 95 potentially feasible cases above used **only** the receiving outlines. [Lev](lev-range172.csv) also has conflicts. This applies to the fixed cameras, sampling intervals, tolerances and fields here. Other cameras or other observations can have different answers.

The viewer shows a second incompatibility. From below, the source neck ends in a sharp step and a much darker surface appears behind it. The closed mesh shows the underside of its inferred base there. The [Arun](arun-ring180.csv) and [Lev](lev-ring180.csv) cut measurements include all level views. The inferred disk is counted in the rendered geometry and reported separately. A cap cannot be made invisible to avoid losing the comparison.

## Reproduction on prepared inputs

```sh
export THRUM_OFFLINE=1
p=proof/80-surface
for who in arun lev
do
  .venv/bin/python "$p/width_support.py" "$who" joint160-10 --out "$p/holdout/$who-width181.csv"
  .venv/bin/python "$p/range_support.py" "$who" joint160-10 \
    --views front left45 left left135 rear right135 right right45 \
    --against front left45 above right45 left right rear left135 right135 below \
    --bins 64 --out "$p/holdout/$who-range172.csv"
  .venv/bin/python "$p/range_support.py" "$who" joint160-10 \
    --views front left45 left left135 rear right135 right right45 \
    --against front left45 above right45 left right rear left135 right135 below \
    --bins 64 --termination -1.96 --outline-only --out "$p/holdout/$who-ring180.csv"
done
.venv/bin/python "$p/foreground_trace.py" arun joint160-10 support160-{01..10} \
  --views left135 rear left45 left front right135 right45 right --out "$p/holdout/arun-steps160.csv"
```

The commands above read the frozen experimental exports. For a fresh build substitute the corresponding checked ten-view tag and prefix from the same run, and use a separate output directory. Passive tracing and saved resampling stages additionally require the original recipe signature. Historical exports and prior results are kept separate.

