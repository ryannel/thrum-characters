# Sensitivity after the 6043e8c freeze

The same 1536 px working grid and two lighting conditions for every portrait. EV reports residual spatial error after removing one median global exposure offset. The RGB column is absolute error per sRGB channel in byte units. High-band gain is the coefficient against the corresponding source image. Check compare-1536.jpg and sensitivity-1536.json in each local folder.

| Input | Control EV | Hybrid EV | Control RGB | Hybrid RGB | Hybrid high-band gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| Five development mean | .3017 | .0411 | 22.48 | 4.79 | .822 |
| Sanaa | .3319 | .0489 | 19.14 | 4.55 | .750 |
| Lev | .2902 | .0430 | 13.69 | 3.68 | .788 |

Mean held-out sensitivity fell from .311 to .046 stops. On the 768 px model grid the corresponding figures were .3165 and .0463. Raw appearance is more invariant on Lev but loses most facial features. Reopened [Sanaa](http://127.0.0.1:5288/?asset=hero&room&person=sanaa) appears smoother and younger than the reference. [Lev](http://127.0.0.1:5288/?asset=hero&room&person=lev) looks pale with shallow nasal structure. Both have a visible mismatch between the sparse sides and detailed centre. Keep the stability test and test a different reconstruction of form and relative pigmentation. Do not select this bake as a finished look.

Both re-exports validated with zero errors and warnings and repeated study 88 blink and foot results. Per-render files and provenance remain in the private cache. No rented GPU or paid API for this study.
