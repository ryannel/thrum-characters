"""Compare cameras at common points on the fixed guide, with no shape refitting.

This is an alignment sensitivity test. A mismatch can be a different person,
pose, local surface, garment, or lighting prediction. Nothing in this test
measures the true hidden profile. Never use a proxy normal in the output.
"""

from itertools import combinations
from functools import lru_cache
import sys
import cv2
import numpy as np
from PIL import Image
from krea_camera import HOME, CAMERAS, project, mannequin, raster
from krea_consistency import silhouette
from krea_catalog import OUT, bank, digest, files
from krea_multi import OBS, validate
from krea_review import publish
from krea_trial import link
from krea_repeat import VIEWS10
from h3_pose_study import visible_centres, regions, face_geometry, source

SENSOR = (682, 1023)
PITCH = SENSOR[0] / 5632
FOLDER = HOME / "correspondence"


def direction(n):
    return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-10)


def separation(a, b):
    if a.shape != b.shape or a.shape[-1] != 3:
        raise ValueError("Check unit direction sizes")
    return np.degrees(
        np.arccos(np.clip(np.sum(direction(a) * direction(b), axis=-1), -1.0, 1.0))
    )


def transform(camera_normals, rotation):
    """Sapiens x-right, y-up, z-near. World-to-camera rotation has axes in rows."""
    if (
        rotation.shape != (3, 3)
        or not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-6)
        or np.linalg.det(rotation) < 0.999
    ):
        raise ValueError("Invalid rotation")
    return direction(camera_normals @ rotation)


@lru_cache(maxsize=1)
def surface():
    x, t, _ = mannequin()
    ref = source()[0]
    _, area = face_geometry(ref, t)
    pos = x[t].mean(axis=1)
    group = regions()
    group.update(body=np.ones(len(t), bool), head=pos[:, 1] > 6.15)
    group["face"] = group["head"] & (pos[:, 2] > 0.93) & (abs(pos[:, 0]) < 0.74)
    group["limbs"] = (pos[:, 1] < -1.0) | ((abs(pos[:, 0]) > 2.2) & (pos[:, 1] < 5.9))
    return x, t, pos, area, group


def save_cameras():
    FOLDER.mkdir(exist_ok=True)
    records = bank.read(OUT / "catalog.json")["records"]
    x, t, mid, _, _ = surface()
    for v in CAMERAS:
        c, _, _ = project(v, False)
        xy = c.project(mid)[:, :2] * PITCH
        visible = visible_centres(x, t, c.R, np.ones(len(t), bool), 0.5)
        if ((xy[visible] < 0) | (xy[visible] >= SENSOR)).any():
            raise ValueError("Outside camera")
        col, row = np.floor(np.clip(xy, [0, 0], np.array(SENSOR) - 1)).astype(int).T
        rec = dict(xy=xy, rotation=c.R, visible=visible)
        for key in ("shape", "flat", "colour", "eligible"):
            path = HOME / (files(v)[key] + ".png")
            if digest(path) != records[v]["sha256"][key]:
                raise ValueError("Check reference images")
            with Image.open(path) as im:
                thumb = cv2.resize(np.asarray(im), SENSOR, interpolation=cv2.INTER_AREA)
            if key == "shape":
                fg = np.uint8(silhouette(thumb))
                keep = cv2.erode(fg, np.ones((3, 3), "uint8"))
                rec["inside"] = keep[row, col] > 0
                rec["subject"] = fg
                r, g, b = cv2.split(thumb.astype("f"))
                rec["garment"] = ((b - r > 28) & (b - g > 16))[row, col]
                rec["skin"] = ((r - b > 25) & (g - b > 5))[row, col]
            if key == "eligible":
                rec["permitted"] = thumb[row, col] == 255
            else:
                rec[key] = thumb[row, col]
        rec["source"] = np.array(digest(OUT / "catalog.json"))
        np.savez_compressed(FOLDER / (v + ".npz"), **rec)
        print(
            v, int(visible.sum()), int((visible & rec["permitted"]).sum()), flush=True
        )


def cameras():
    data = {}
    for v in CAMERAS:
        with np.load(FOLDER / (v + ".npz"), allow_pickle=False) as ar:
            q = dict(ar)
        if str(q["source"]) != digest(OUT / "catalog.json") or not np.array_equal(
            q["rotation"], project(v, False)[0].R
        ):
            raise ValueError("Changed inputs or camera")
        data[v] = q
    return data


def ev(rgb):
    x = rgb.astype(float) / 255.0
    z = np.where(x < 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    return np.log2(np.maximum(z @ [0.2126, 0.7152, 0.0722], 1e-6))


def quantiles(data, weights):
    if not len(data):
        return None
    if (
        data.shape != weights.shape
        or not np.all(np.isfinite(data))
        or (weights <= 0).any()
    ):
        raise ValueError("Check quantile inputs")
    order = np.argsort(data)
    q = np.cumsum(weights[order])
    return np.interp([0.5, 0.9, 0.99], q / q[-1], data[order]).round(4).tolist()


def shared(data):
    _, _, _, area, group = surface()
    valid = {v: q["inside"] & q["visible"] for v, q in data.items()}
    multi = sum(valid.values())
    permit = sum(q["permitted"] & valid[v] for v, q in data.items())
    mixed = np.logical_or.reduce(
        [valid[v] & q["garment"] for v, q in data.items()]
    ) & np.logical_or.reduce([valid[v] & q["skin"] for v, q in data.items()])
    numbers = {}
    for key, mask in group.items():
        required = mask & (multi >= 2)

        def weight(chosen):
            return round(float(area[mask & chosen].sum() / area[mask].sum()), 5)

        numbers[key] = dict(
            seen=weight(multi > 0),
            two=weight(required),
            colourTwo=weight(permit >= 2),
            garmentSkin=weight(mixed),
            tested=int(required.sum()),
        )
    pairs = {}
    for name in ("shape", "flat", "colour"):
        viewEV = {v: ev(q[name]) for v, q in data.items()}
        totals = []
        mass = []
        for a, b in combinations(CAMERAS, 2):
            keep = valid[a] & valid[b] & data[a]["permitted"] & data[b]["permitted"]
            err = np.abs(viewEV[a][keep] - viewEV[b][keep])
            mass.append(area[keep])
            totals.append(err)
        pairs[name] = dict(
            percentiles=quantiles(np.concatenate(totals), np.concatenate(mass)),
            count=sum(len(x) for x in totals),
        )
    return dict(coverage=numbers, stops=pairs)


def normals(data):
    plan = bank.read(OBS / "cameras.json")
    x, t, _, area, group = surface()
    directions = {}
    sign_check = {}
    guide = face_geometry(x, t)[0]
    for v, q in data.items():
        validate(v, plan, OBS)
        with np.load(OBS / (v + ".npz"), allow_pickle=False) as sample:
            n = sample["normal_body"]
        if tuple(n.shape[1::-1]) != SENSOR:
            raise ValueError("Check body observation dimensions")
        coords = (q["xy"] - 0.5).astype("f").reshape(-1, 1, 2)
        sample = cv2.remap(
            n, coords, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )[:, 0]
        q["observed"] = (
            q["inside"]
            & q["visible"]
            & (np.linalg.norm(sample, axis=1) > 0.25)
            & (sample[:, 2] > 0.05)
        )
        directions[v] = transform(sample, q["rotation"])
        if v == "front":
            good = q["observed"] & ((guide @ q["rotation"][2]) > 0.7)
            for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                err = separation(guide, transform(sample * [sx, sy, 1], q["rotation"]))
                sign_check[f"{sx},{sy}"] = quantiles(err[good], area[good])
            if min(sign_check, key=lambda k: sign_check[k][0]) != "1,1":
                raise ValueError("Check Sapiens convention")
    rows = {}
    groups = {}
    totals = {k: [] for k in group}
    errors = {v: [] for v in data}
    for a, b in combinations(CAMERAS, 2):
        test = data[a]["observed"] & data[b]["observed"]
        d = separation(directions[a], directions[b])
        if test.any():
            rows[a + "-" + b] = dict(
                count=int(test.sum()), degrees=quantiles(d[test], area[test])
            )
            for k, mask in group.items():
                m = test & mask
                if m.any():
                    totals[k].append((d[m], area[m]))
        for v in (a, b):
            errors[v].append(np.where(test, d, np.nan))
    for k, items in totals.items():
        if items:
            err, weights = [np.concatenate(q) for q in zip(*items)]
            groups[k] = dict(
                count=len(err),
                degrees=quantiles(err, weights),
                within15=round(float(weights[err <= 15].sum() / weights.sum()), 5),
            )
    # Each camera colours its own first visible triangles. Never impute
    # correspondence at a background or an unobserved part of the guide.
    pics = {}
    for v, maps in errors.items():
        multi = np.stack(maps)
        use = np.any(np.isfinite(multi), axis=0)
        values = np.full(len(t), -1.0)
        values[use] = np.nanmedian(multi[:, use], axis=0)
        cam, q, _ = project(v, False)
        q[:, :2] *= PITCH
        hit, _, _ = raster(q, t, *SENSOR)
        valid = hit >= 0
        err = values[hit]
        rgb = np.full((*hit.shape, 3), [26, 29, 30], np.uint8)
        rgb[valid] = [70, 76, 80]
        measured = valid & np.uint8(data[v]["subject"]).astype(bool) & (err >= 0)
        rgb[measured] = [78, 184, 171]
        rgb[measured & (err > 15)] = [244, 197, 91]
        rgb[measured & (err > 30)] = [241, 102, 105]
        name = "crossnormal" + v
        path = HOME / (name + ".png")
        if path.with_suffix(".sent").exists():
            raise ValueError("Protect sampling record")
        Image.fromarray(rgb).save(path)
        pics[name] = dict(photo=digest(path), size=list(SENSOR))
    key = publish("direction-agreement", dict(zip(VIEWS10, pics)), pics)
    visuals = bank.read(OUT / "catalog.json")["keys"]
    return dict(
        pairs=rows,
        groups=groups,
        convention=sign_check,
        key=key,
        url=link(visuals["shape"], key, "Fit", "Front"),
    )


def run(action):
    if action == "project":
        save_cameras()
    if action not in ("project", "review"):
        raise ValueError(action)
    data = cameras()
    result = shared(data)
    print(result["stops"], flush=True)
    print(result["coverage"]["body"], flush=True)
    if action == "review":
        result["normal"] = normals(data)
        print(result["normal"]["groups"]["body"])
    (OUT / ("camera-" + action + ".json")).write_bytes(bank.encode(result))
    return result


if __name__ == "__main__":
    run(*sys.argv[1:])
