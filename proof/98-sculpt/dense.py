"""Cross-engine test against every vertex, including all UV duplicates."""

import argparse
import time
import json
import subprocess
import numpy as np
from scipy.spatial import cKDTree
from target import HOME, HERE, digest, read, write
from inspect_master import evaluated, open_file
from interior import components
from studio import save, board, image, buffer
from raster import interp


def stream(folder, frames):
    doc = read(folder / "runtime.json")
    path = folder / "Orla-E.glb"
    if doc["sha256"] != digest(path) or doc["source"] != digest(
        folder / "Orla-E.blend"
    ):
        raise ValueError("Check input lineage")
    if min(frames) != 1 or max(frames) > doc["frames"] or frames != sorted(set(frames)):
        raise ValueError("Frames must increase from the bind")
    command = ["node", str(HERE / "readback.mjs"), str(path), doc["clips"][0]["name"]]
    result = subprocess.run(
        command + [str((f - 1) / doc["fps"]) for f in frames],
        capture_output=True,
        check=True,
    )
    buf = result.stdout
    header = int.from_bytes(buf[:4], "little")
    if not 0 < header < 65536:
        raise ValueError("Check stream header")
    info = json.loads(buf[4 : 4 + header])
    start = 4 + header
    count = 0
    tri = []
    for p in info:
        index = np.frombuffer(buf, dtype="<i4", offset=start, count=p["indices"])
        if index.min() < 0 or index.max() >= p["points"]:
            raise ValueError("Invalid primitive")
        tri.append(index.reshape(-1, 3) + count)
        count += p["points"]
        start += 4 * p["indices"]
    poses = np.frombuffer(buf, dtype="<f4", offset=start).reshape(len(frames), count, 3)
    if not np.isfinite(poses).all():
        raise ValueError("Bad animation")
    return info, np.vstack(tri), poses


def weld(source, v, t, r, info, tri, base):
    """Match within each disjoint component by bind position and test fixed identities."""
    keys = {"Master": 0, "Tongue": 5}
    groups = []
    for row in info:
        name = row["name"]
        if name.startswith("Globe"):
            tag = 1
        elif name.startswith("Dental_arches"):
            tag = 4
        else:
            tag = keys[name]
        groups.append(np.full(row["points"], tag, dtype=np.int8))
    groups = np.concatenate(groups)
    mapping = np.full(len(base), -1)
    maximum = 0.0
    for tag in [0, 1, 4, 5]:
        src = np.unique(t[np.isin(r, {0: [0], 1: [1, 2, 3], 4: [4, 6], 5: [5]}[tag])])
        use = np.flatnonzero(groups == tag)
        d, j = cKDTree(v[src]).query(base[use])
        maximum = max(maximum, float(d.max()))
        mapping[use] = src[j]
    if np.min(mapping) < 0 or maximum > 0.009:
        raise ValueError(("Registration", source, maximum))
    if np.any((groups[tri] != groups[tri[:, 0], None])):
        raise ValueError("Mixed triangles")
    # Keep explicit two-material dental tags for enamel/gingiva contact policy.
    original_tags = []
    teeth = 0
    for p in info:
        if p["name"].startswith("Dental_arches"):
            tag = (4, 6)[teeth]
            teeth += 1
        elif p["name"].startswith("Globe"):
            tag = 1
        else:
            tag = keys[p["name"]]
        original_tags.append(np.full(p["indices"] // 3, tag, dtype=np.uint8))
    ids, inv = np.unique(mapping, return_inverse=True)
    if np.count_nonzero(groups == 0) and len(np.unique(mapping[groups == 0])) != len(
        np.unique(t[r == 0])
    ):
        raise ValueError("Incomplete skin mapping")
    return groups, mapping, ids, inv, np.concatenate(original_tags)


def heat(v, t, err, frame):
    y = {1: -16, 17: 11, 43: -36, 97: 49}.get(frame, 33)
    buf = buffer(v, t, [0, 859, 44], span=1811, size=(582, 779), yaw=y, pitch=5)
    hit, b, z, n, k = buf
    d = interp(err[:, None], t, hit, b)[..., 0]
    knots = [0.0, 0.04, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
    palette = np.array(
        [
            [0.15, 0.22, 0.33],
            [0.21, 0.32, 0.5],
            [0.016, 0.61, 0.68],
            [0.17, 0.77, 0.68],
            [0.96, 0.79, 0.34],
            [1.0, 0.47, 0.15],
            [0.94, 0.18, 0.10],
            [0.94, 0.08, 0.54],
        ]
    )
    colours = np.stack([np.interp(d, knots, x) for x in palette.T], -1)
    return image(buf, base=colours, light=-38, up=26)


def check(label, frames, contacts=True):
    started = time.monotonic()
    out = HOME / label
    setup = read(out / "runtime.json")
    parts, tri, cloud = stream(out, frames)
    print(
        "read", round(time.monotonic() - started, 2), cloud.shape, len(tri), flush=True
    )
    body, rig = open_file(out)
    body.modifiers["Sculpt detail"].levels = setup["level"]
    base, t, r = evaluated(1)
    groups, mapping, unique, inv, tags = weld(label, base, t, r, parts, tri, cloud[0])
    _, once = np.unique(mapping, return_index=True)
    f = inv[tri]
    skin = groups == 0
    count = int((skin).sum())
    n = int(len(np.unique(mapping[skin])))
    if len(once) != len(unique):
        raise ValueError("Unwelded geometry")
    print("master skin", count, n, "total", len(unique), len(base), flush=True)
    results = {}
    visuals = []
    for frame, points in zip(frames, cloud):
        target = evaluated(frame, False)
        error = np.linalg.norm(target[mapping] - points, axis=1)
        body_error = error[skin]
        seam = np.linalg.norm(points[once][inv] - points, axis=1)
        welded = points[once]
        record = dict(
            mm=np.percentile(body_error, [50, 95, 99, 99.9, 100]).round(6).tolist(),
            over_one=int((body_error > 1.0).sum()),
            peak_mm=float(error.max()),
            seam_mm=float(seam.max()),
            floor_mm=float(welded[:, 1].min()),
        )
        if contacts:
            contact, pairs = components(welded, f, tags)
            record["contacts"] = contact
            if contact:
                selected = pairs[(tags[pairs] == 0).any(1)]
                if len(selected):
                    centres = base[unique[f[selected]]].mean(axis=(1, 2))
                    record["bounds"] = (
                        np.percentile(centres, [0, 100], axis=0).round(2).tolist()
                    )
        results[str(frame)] = record
        if frame in (1, 17, 43, 97):
            visuals.append((frame, heat(welded, f, error[once], frame)))
        if frame in (1, 17, 43, 97, 145) or (contacts and contact):
            print(frame, record, flush=True)
    if visuals:
        save(
            board(
                [[p for frame, p in visuals]],
                [
                    f"Frame {k}  /  max {results[str(k)]['mm'][-1]:.2f} mm"
                    for k, p in visuals
                ],
                title="ORLA     /     E           •       Skin error   /   cyan 0.25    amber 1    red 4 mm",
            ),
            out / "transfer.jpg",
        )
    seconds = time.monotonic() - started
    write(
        out / "dense.json",
        dict(
            source=setup["sha256"],
            frames=results,
            unique=len(unique),
            master=len(base),
            skin=n,
            skin_file=count,
            seconds=seconds,
            contacts=contacts,
        ),
    )
    print("done", round(seconds, 2), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--label", required=True)
    cli.add_argument("--all", action="store_true")
    cli.add_argument("--skip-contacts", action="store_true")
    cli.add_argument(
        "--frames", nargs="+", type=int, default=[1, 17, 43, 71, 97, 104, 145]
    )
    args = cli.parse_args()
    check(
        args.label,
        list(range(1, 146)) if args.all else args.frames,
        not args.skip_contacts,
    )
