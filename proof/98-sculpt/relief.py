"""Separate normal and depth contributions before trusting any auxiliary volume."""

from target import HOME, read_fields, write
from bind import load
from studio import save, render, board
from harness.surface import unpinch, body_quads, Sensor, Integrator, dot, stats
from base import triangles, normals, ramp, catmull
from raster import interp
import numpy as np
import time, argparse


def instrument(fit, x):
    return [Sensor(ob, x[fit.chunk[ob.name]], read_fields(ob.name)) for ob in fit.views]


def metrics(v, q, sensors):
    n = normals(v, q)
    f = triangles(q)
    result = {}
    for s in sensors:
        ob = s.view
        hit, b, z = ob.raster(v, f, s.cam)
        good = hit >= 0
        both = good & ob.mask
        valid = both & s.fields["valid"]
        a = interp(n, f, hit[valid], b[valid])
        from harness.orbit import rotate

        a = a @ rotate(s.cam[None])[0].T
        c = dot(a, s.fields["normal"][valid]) / np.maximum(
            1.0e-6, np.linalg.norm(a, axis=1)
        )
        angular = np.degrees(np.arccos(np.clip(c, -1, 1)))
        y = np.where(valid)[0] / len(valid)
        torso = (y > 0.175) & (y < 0.83)
        result[ob.name] = dict(
            iou=round(float(both.sum() / (good | ob.mask).sum()), 6),
            normal_deg=stats(angular),
            core_deg=stats(angular[torso]),
            inside=int(valid.sum()),
        )
    avg = lambda k: float(np.mean([r[k][1] for r in result.values()]))
    print(
        "mean",
        round(np.mean([r["iou"] for r in result.values()]), 5),
        round(avg("normal_deg"), 3),
        round(avg("core_deg"), 3),
        flush=True,
    )
    return result


def confidence(v, skin, bones):
    weights = lambda keys: skin[
        :, [i for i, k in enumerate(bones[:-2]) if any(s in k for s in keys)]
    ].sum(1)
    distal = weights(("Hand", "Foot", "ToeBase"))
    top = weights(("Head",))
    return (1 - 0.985 * ramp(0.28, 0.92, top)) * (1 - 0.79 * ramp(0.18, 0.86, distal))


def integrate(v, q, free, sensors, steps, options, prior=None, scale=0.010):
    solution = Integrator(v, q, free, scale=scale)
    logs = []
    for i in range(steps):
        current = solution.geometry()
        n = normals(current, q)
        signals = [s.scatter(current, n, solution.f) for s in sensors]
        borders = [s.contours(current, solution.n0, solution.f) for s in sensors]
        row = solution.step(signals, borders, prior=prior, **options)
        row["gauge"] = {s.view.name: sig[-1] for s, sig in zip(sensors, signals)}
        logs.append(row)
    result = solution.geometry()
    return result, logs


def preview(v, q, dest):
    samples, tiles = catmull(len(v), q)
    vertices = samples @ v * 1000
    f = triangles(tiles)
    parts = []
    for a, b, light in [(0, 0, -36), (-48, 5, 39), (-90, 0, -47), (152, 7, -54)]:
        parts.append(
            render(
                vertices,
                f,
                [0, 855, 39],
                span=1820,
                size=(420, 705),
                yaw=a,
                pitch=b,
                light=light,
            )
        )
    save(board([parts]), dest)


def solve(method):
    start = time.monotonic()
    out = HOME / "safe"
    out.mkdir(exist_ok=True, parents=True)
    fit, x = load()
    s = fit.space
    st = fit.stance(x)
    q = body_quads()
    sensors = instrument(fit, x)
    v = unpinch(st)
    free = confidence(v, s.skin, s.bones)
    notes = []
    if method == "rest":
        pass
    elif method in ("normals", "maps", "depth"):
        settings = dict(
            range_gain=0.0 if method == "normals" else 0.28,
            photo=0.0 if method == "depth" else 1.0,
        )
        v, notes = integrate(v, q, free, sensors, 6, settings)
    else:
        raise ValueError(method)
    print(method, round(time.monotonic() - start, 2), flush=True)
    meta = dict(
        seconds=round(time.monotonic() - start, 2),
        log=notes,
        metrics=metrics(v, q, sensors),
    )
    np.savez(out / (method + ".npz"), v=v, q=q, free=free)
    write(out / (method + ".json"), meta)
    preview(v, q, out / (method + ".jpg"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("method", nargs="+", choices=("rest", "normals", "depth", "maps"))
    for m in cli.parse_args().method:
        solve(m)
