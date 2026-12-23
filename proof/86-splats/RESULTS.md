# Oriented splats transfer a small rasterization advantage

Frozen in 9fcf932 before evaluating Sanaa or Lev. Means over three views per person. Coverage and error are measured on the triangle reference mask.

| Group | Footprint | Covered fraction | Linear RGB MAE | Spill px |
| --- | --- | ---: | ---: | ---: |
| Five development | Circular | .999902 | .015634 | 827.00 |
| Five development | Oriented | .999916 | .015097 | 811.53 |
| Two held out | Circular | .999947 | .009786 | 851.17 |
| Two held out | Oriented | .999963 | .009435 | 827.00 |

Mean comparison time was 1.026 s per development character and 1.055 s per held-out character on the local CPU. No rented GPU or API spend.

I inspected all seven comparisons. The oriented splats trimmed a little blur at grazing angles and reduced mean held-out error by 3.59%. Thin wisps at the ears, occasional soft rims and the original projection boundaries at the temples remain. Neither representation restored the missing likeness cues. Keep triangles as the portable carrier. An optimized residual attached to a deforming surface still deserves a separate test with independently supervised views and lights. These measurements do not evaluate that idea.
