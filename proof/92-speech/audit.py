"""Audit wet margin contact and occlusion from resampled GLB poses in Three.js."""

from scratch import ROOT, CACHE, cues
from pathlib import Path
import numpy as np, subprocess, sys, json, time
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(ROOT / "pipeline"))
from raster import raster
from take_voice import limit_margin, events


def sample(file, line, times):
    raw = subprocess.check_output(
        [
            "node",
            str(Path(__file__).with_name("sample.mjs")),
            str(file),
            line,
            *map(str, times),
        ]
    )
    cursor = 0

    def read(count, dtype="i"):
        nonlocal cursor
        x = np.frombuffer(raw, dtype=dtype, offset=cursor, count=count)
        cursor += count * 4
        return x

    sizes = []
    for j in range(3):
        n, k = read(2)
        sizes.append((n, read(k).reshape(-1, 3)))
    ref = read(3 * sizes[0][0], "f").reshape(-1, 3) * 1000
    frames = [
        [(read(n * 3, "f").reshape(-1, 3), tri) for n, tri in sizes] for t in times
    ]
    if cursor != len(raw):
        raise ValueError("Stream")
    return ref, frames


def opening(margin, split):
    # Compare upper and lower margins at identical x across the central 60%.
    x0 = max(margin[:split, 0].min(), margin[split:, 0].min())
    x1 = min(margin[:split, 0].max(), margin[split:, 0].max())
    x = np.linspace(0.8 * x0 + 0.2 * x1, 0.2 * x0 + 0.8 * x1, 77)

    def interp(arc):
        y = arc[arc[:, 0].argsort()]
        return np.stack([np.interp(x, y[:, 0], y[:, j]) for j in (1, 2)], 1)

    gap = interp(margin[:split]) - interp(margin[split:])
    return [
        float(i)
        for i in [
            gap[:, 0].min(),
            np.mean(gap[:, 0]),
            gap[:, 0].max(),
            np.linalg.norm(gap, axis=1).max(),
        ]
    ]


def exposed(frame, point, yaw, pitch):
    R = Rotation.from_euler("yx", [yaw, pitch], degrees=True).as_matrix()
    layers = []
    for verts, tri in frame:
        p = (verts - point) @ R.T
        a, b, c = p[tri].transpose(1, 0, 2)
        valid = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) > (b[:, 1] - a[:, 1]) * (
            c[:, 0] - a[:, 0]
        )
        _, _, z = raster(p * [8, -8, 1] + [320, 184, 0], tri[valid], 640, 368)
        layers.append(z)
    layer = np.argmax(layers, axis=0)
    return [np.count_nonzero(layer == i) / 64 for i in (1, 2)]


def audit(n, line, control=False, root=CACHE):
    out = root / n
    data, _ = cues(n, line)
    ev = events(data)
    marks = [(k, t) for k, t, _ in ev]
    # Sub-frame probes bracket each closure. Also inspect neutral and smile.
    marks += [
        (k, t + delta) for k, t, _ in ev if k in "bmp" for delta in [-0.010, 0.010]
    ]
    marks += [("rest", 4.26), ("smile", 5.99)]
    model = ROOT / ".cache/relief90" / n if control else out
    ref, frames = sample(
        model / "roundtrip.glb", "Approach" if control else line, [t for k, t in marks]
    )
    d = np.load(ROOT / ".cache/light87" / n / "body.npz")
    mat, split = limit_margin(d["f"], len(d["v"]))
    distance, index = cKDTree(ref).query(mat @ (d["v"] * 1000))
    if distance.max() > 0.05:
        raise ValueError(("Incorrect landmarks", distance.max(), np.median(distance)))
    records = []
    for (k, t), frame in zip(marks, frames):
        points = frame[0][0][index]
        gap = opening(points, split)
        region = points[split // 2]
        areas = [exposed(frame, region, *a) for a in [(0, 0), (-35, 10), (32, -9)]]
        records.append(
            dict(k=k, t=round(t, 4), mm=np.round(gap, 4).tolist(), visible=areas)
        )
    closure = [item for item in records if item["k"] in "bmp"]
    stats = {
        "maxGap": max(item["mm"][3] for item in closure),
        "minVertical": min(item["mm"][0] for item in closure),
        "maxInside": max(sum(pair) for item in closure for pair in item["visible"]),
        "maxOpen": max(item["mm"][2] for item in records),
        "maxTongue": max(pair[1] for item in records for pair in item["visible"]),
    }
    return dict(
        maxRegistrationMm=round(float(distance.max()), 4), stats=stats, samples=records
    )


if __name__ == "__main__":
    for n in sys.argv[1:]:
        started = time.monotonic()
        result = {}
        for line in ["control", "Approach", "Reply"] + (
            ["Pickup"] if (CACHE / n / "Pickup.json").exists() else []
        ):
            record = audit(
                n, "Approach" if line == "control" else line, line == "control"
            )
            print(n, line, record["stats"], flush=True)
            result[line] = record
        result["seconds"] = round(time.monotonic() - started, 2)
        (CACHE / n / "contact.json").write_text(json.dumps(result, indent=2))
