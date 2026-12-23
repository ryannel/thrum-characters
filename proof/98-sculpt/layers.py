"""Body-space refinement. Derive each scale from the previous edited level."""

import time
import numpy as np
from target import HOME, write
from harness.surface import ratio
from base import triangles, catmull
from bind import load
from relief import preview, metrics, integrate, instrument


def run(name="maps", levels=2):
    out = HOME / "layers" / name
    out.mkdir(exist_ok=True, parents=True)
    fit, x = load()
    s = instrument(fit, x)
    src = np.load(HOME / "safe" / (name + ".npz"))
    v, q, free = src["v"], src["q"], src["free"]
    for level in range(1, levels + 1):
        start = time.monotonic()
        op, q = catmull(len(v), q)
        v = op @ v
        free = op @ free
        options = dict(
            radius=0.021 if level == 1 else 0.010,
            stiff=0.22,
            retention=0.14,
            range_gain=0.12 / level,
            photo=1.0,
            edge_gain=0.047 / level,
            limit=0.011 / level,
        )
        ref = v.copy()
        print(level, len(v), flush=True)
        v, steps = integrate(
            ref, q, free, s, 4 if level == 1 else 3, options, scale=0.008 / level
        )
        factor = ratio(ref, v, triangles(q))
        result = dict(
            level=level,
            steps=steps,
            min_area=float(factor.min()),
            metrics=metrics(v, q, s),
            seconds=round(time.monotonic() - start, 2),
        )
        prefix = f"level{level}"
        np.savez(out / (prefix + ".npz"), v=v, q=q, free=free, delta=v - ref)
        write(out / (prefix + ".json"), result)
        print(level, result["seconds"], "s", result["min_area"], flush=True)
        if level == 1:
            preview(v, q, out / (prefix + ".jpg"))
        else:
            from studio import save, render, board

            f = triangles(q)
            save(
                board(
                    [
                        [
                            render(
                                v * 1000,
                                f,
                                [0, 855, 39],
                                span=1820,
                                size=(490, 839),
                                yaw=yaw,
                                pitch=pitch,
                                light=light,
                            )
                            for yaw, pitch, light in [
                                (0, 0, -36),
                                (-48, 5, 39),
                                (-90, 0, -47),
                                (152, 7, -54),
                            ]
                        ]
                    ]
                ),
                out / (prefix + ".jpg"),
            )


if __name__ == "__main__":
    run()
