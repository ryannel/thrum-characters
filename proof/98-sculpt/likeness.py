"""Landmark registration of native crops and optional dedicated portrait cameras."""

from target import HOME, FIT, read, write
from details import window
from bind import load
from studio import save, board, image
from harness.patch import patch, evaluate
from harness.surface import ratio, adjacency, damp_foldovers
from harness.cranial import wrap, landmarks, Framing, refine_camera
from harness.orbit import rotate
from harness.contact import crossings
from base import triangles, normals, ramp, unit
from raster import interp
from PIL import Image
import cv2, numpy as np
import argparse, time


def setup(v, optics=None, *, use_portraits=True):
    fit, x = load()
    pool = {}
    # Pivot on the head, not at the middle of the body.
    pivot = np.array(
        [v[133, 0], v[133, 1], (v[133, 2] + v[v[:, 1] > v[747, 1], 2].min()) * 0.5]
    )
    if use_portraits and "portraits" in read(HOME / "lock.json"):
        from harness.portrait import pupil_scale, calibration, frame

        if optics is None:
            optics = {}
        if not optics:
            front = next(o for o in fit.views if o.name == "front")
            w = window("front", body=True)
            sensor = patch(front, x[fit.chunk["front"]], w, True)
            ipd = pupil_scale(sensor, w["points"], v)
            for ob in fit.views:
                if ob.name != "rear":
                    optics[ob.name] = calibration(ob.name, v, window(ob.name), ipd)
        if set(optics) != set(FIT) - {"rear"}:
            raise ValueError("Missing portrait lenses")
    else:
        optics = {}
    for ob in fit.views:
        if ob.name in optics:
            pool[ob.name] = frame(ob.name, optics[ob.name], window(ob.name), pivot)
            continue
        w = window(ob.name, body=True)
        s = patch(ob, x[fit.chunk[ob.name]], w, True)
        pool[ob.name] = Framing(s, w["points"], pivot, np.zeros(6))
    return pool


def power(v):
    return ramp(v[747, 1] - 0.040, v[747, 1] - 0.005, v[:, 1])


def check(v, q, cams, title):
    free = power(v)
    out = {}
    tags = landmarks()
    for k, s in cams.items():
        tuned, offset = s.fitted()
        val = evaluate(tuned, v, q, free, offset)
        marks = []
        if len(s.marks):
            p = s.raw(v[tags[:, 0].astype(int)])[:, :2]
            gap = (p - s.marks[tags[:, 1].astype(int), :2]) * tuned.view.pitch * 1000
            marks = (
                np.percentile(np.linalg.norm(gap, axis=1), [50, 90]).round(3).tolist()
            )
        out[k] = dict(
            **val,
            correction=s.delta.round(7).tolist(),
            cam=tuned.cam.round(6).tolist(),
            shift=offset.round(6).tolist(),
            marks=marks,
        )
    print(
        title,
        {k: (z["overlap"], z["deg"][0], z["marks"][:1]) for k, z in out.items()},
        flush=True,
    )
    return out


def head_image(v, q, s, w):
    f = triangles(q)
    sensor, offset = s.fitted()
    ob = sensor.view
    hit, b, z = ob.raster(v + offset, f, sensor.cam)
    facing = unit(interp(normals(v, q), f, hit, b)) @ rotate(sensor.cam[None])[0].T
    grid = image((hit, b, z * 1000, facing.astype("f"), 0.001 / ob.pitch), light=-36)
    silhouette = hit >= 0
    im = w["rgb"].copy()
    a = cv2.findContours(silhouette.astype("u1"), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[
        0
    ]
    cv2.drawContours(im, a, -1, (17, 91, 119), 3, cv2.LINE_AA)
    for vertex, _, sd in landmarks():
        p = s.raw(v[[int(vertex)]])[0, :2]
        cv2.circle(im, tuple(p.round().astype(int)), 4, (60, 180, 182), -1)
    return [Image.fromarray(w["rgb"]), Image.fromarray(im), grid]


def compare(v, q, cams, dst, keys=FIT):
    rows = []
    for k in keys:
        im = head_image(v, q, cams[k], window(k))
        rows.append(
            [
                a.crop((85, 65, 688, 764)).resize((324, 376), Image.Resampling.LANCZOS)
                for a in im
            ]
        )
    save(board([rows[i] + rows[i + 1] for i in range(0, len(rows), 2)]), dst, 1640)


def reload(v, folder):
    inp = read(folder / "lenses.json")
    if inp["source"] != read(HOME / "lock.json")["fingerprint"]:
        raise ValueError("Check capture IDs")
    pool = setup(v, inp.get("portraits"), use_portraits=bool(inp.get("portraits")))
    for key, camera in pool.items():
        camera.pivot = np.array(inp["pivot"])
        camera.delta = np.array(inp["calibrated"][key]["correction"])
    return pool


def run(label, source):
    out = HOME / label
    out.mkdir(exist_ok=True, parents=True)
    t = time.monotonic()
    raw = np.load(HOME / source / "level0.npz")
    v = raw["v"]
    q = raw["q"]
    optics = {}
    cams = setup(v, optics)
    frontal = cams["front"]
    spec = dict(
        pivot=frontal.pivot.tolist(), source=read(HOME / "lock.json")["fingerprint"]
    )
    if optics:
        spec["portraits"] = optics
    spec["body"] = check(v, q, cams, "body")
    m = wrap(v, frontal.sensor, frontal.marks)
    save_vertices = v + m(v)
    print("first area", ratio(v, save_vertices, triangles(q)).min(), flush=True)
    fitted, weights = damp_foldovers(
        v, save_vertices, triangles(q), adjacency(q, len(v))[-1]
    )
    print(
        "damped",
        int((weights < 1).sum()),
        "contacts",
        len(crossings(fitted, triangles(q))),
        flush=True,
    )
    spec["landmark"] = check(fitted, q, cams, "landmarks")
    for k, s in cams.items():
        trace = refine_camera(s, fitted, q, power(fitted), steps=9)
        print(k, trace, s.fitted()[0].cam.round(3), flush=True)
    spec["calibrated"] = check(fitted, q, cams, "fit")
    spec["same_camera_control"] = check(v, q, cams, "control")
    np.savez(out / "initial.npz", v=fitted, q=q, **m.save())
    compare(fitted, q, cams, out / "registration.jpg")
    spec["seconds"] = round(time.monotonic() - t, 2)
    write(out / "lenses.json", spec)
    print("elapsed", spec["seconds"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--label", default="lenses")
    cli.add_argument("--source", default="cap")
    args = cli.parse_args()
    run(args.label, args.source)
