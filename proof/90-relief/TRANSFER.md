# Transfer from d2ba7bf

The direction proposal beat both height trials on each side of both holdouts. These are angular errors against generated normal views after Blender and glTF readback. A score measures view agreement on supported skin only. The scorer excludes low-confidence borders and apertures.

| Subject and view | Study 87 mean / p95 | Study 90 mean / p95 |
|---|---:|---:|
| Sanaa left | 19.389 / 44.970 | 11.671 / 26.585 |
| Sanaa right | 22.130 / 48.447 | 13.257 / 28.935 |
| Lev left | 17.618 / 37.049 | 13.452 / 25.480 |
| Lev right | 19.436 / 46.356 | 14.087 / 46.066 |

The biggest visual change is on Sanaa. The brow furrow, forehead folds and lines below the eye now catch a grazing light in plain clay. Pigment remains too warm, folds die out at a smooth temple and the nose base still looks outlined. Lev has a particularly harsh hollow near the side of the cheek, with a second hollow at the temple. The upper tail on his right view barely improved. His nose projection is still wrong. Use this layer as an editable study, with a separate geometry check. No movement-dependent crease drivers here.

Khronos validation returned zero errors and warnings on all seven exports. Blender warns of truncating excess joint influences and shared material inputs. Contact checks remained within 1 mm on Approach, with Sanaa and Lev at .232 and .198 mm peak planted ankle drift. I inspected the matched frames and decoded motion sheets of every export. Seated rise, four steps and facial motion remain continuous, with conspicuously rigid clothing, stiff hands and a broad open mouth at speech peaks. No audio or linguistic performance. The source subjects have no hair on the head in these tests. The stock outfit and body build are inferred.

Sanaa and Lev took 1.43 / 1.24 seconds to bake and 4.42 / 4.22 seconds to republish. Each 640 × 720 movie took 24.5–25.8 seconds locally. No GPU rental or API cost. With view.py running, run from root.

```sh
.venv/bin/python proof/90-relief/movie.py mara ivar orla arun ren sanaa lev
# Decode retained take.mp4 files again and rebuild film.jpg without a server
.venv/bin/python proof/90-relief/movie.py --check mara ivar orla arun ren sanaa lev
```

[Review Sanaa](http://127.0.0.1:5290/?person=sanaa&asset=relief&room&detail) and [review Lev](http://127.0.0.1:5290/?person=lev&asset=relief&room&detail). Files are private under .cache/relief90/NAME. The Blender master is take.blend and runtime export is roundtrip.glb.
