# Hair transfer after e227fdb

Ran the same replay as in README with Sanaa and Lev, adding --clip Pickup alongside --clip Approach. The original portraits here show bare scalps. These are interchangeable example styles, with no aesthetic approval implied. Earlier signed cuts remain untouched.

| Recipient | Cut | Head intersections at translation / warp / fit | Largest root drift, mm | Build and audit, seconds |
| --- | --- | --- | ---: | ---: |
| Sanaa | Mara | 138 / 13 / 0 | .096 | 57 |
| Sanaa | Ivar | 259 / 24 / 0 | .153 | 55 |
| Sanaa | Combed Mara | inherited, retested | .096 | 49 |
| Lev | Mara | 207 / 22 / 0 | .107 | 56 |
| Lev | Ivar | 337 / 14 / 0 | .138 | 56 |
| Lev | Combed Mara | inherited, retested | .107 | 49 |

Six GLBs passed validation and each tested clear of head and jacket at 110 samples across three clips and two forced gusts. This checks ribbon triangles at those poses. It leaves continuous collisions, the root layer, self-collision, the eyes and the fit to any other garment unproven. The wind allowance clamped 403 and 301 tips respectively in the fitted cuts. The comb moved 1,198 and 1,308 ribbons by more than 1 mm respectively. The frozen fallback repaired one missing tangent on Lev's swap at vertex 34060. Each style's moving-light sheet took 1–2 seconds. Rendering and decoding 210 frames plus dialogue took 5.9–6.2 seconds per clip locally. Both native viewer control tests passed. No provider calls or rentals, $0.

Inspected the six crown, nape, motion and gust sheets, compared the fitted styles with the portraits and edited crowns and reviewed both moving takes on each recipient. No obvious detaching roots. The curls can read as a single shiny object, especially from behind. The roots at the temples on the sweep look stencilled. Neither style fixes the very bright eye whites, shallow ears or lost skin tone in the underlying face. The comb difference is subtle at the distance of the full shot. This is a mechanics result, with work still needed on cut-specific response and surface appearance.

[Review Sanaa](http://127.0.0.1:5293/?asset=groom&person=sanaa&room&clip=Pickup) · [Review Lev](http://127.0.0.1:5293/?asset=swap&person=lev&room). Local comparison in .cache/groom93/changes-sanaa-lev.jpg and MP4s under .cache/groom93/final/NAME.
