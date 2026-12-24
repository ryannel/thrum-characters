"""Read the same neutral and posed camera through both instruments and a live file."""

from dataclasses import dataclass
import numpy as np
from face_angles import observed, recorded
from cache100 import verify, proof, valid, read, digest
from take100 import observation, arrays
from target import HOME, SUBJECT
from inspection.plane import Plane
from inspection.projection import draw
from inspection.regions import head_regions
from inspection.measure import field, delta, Reading
from base import triangles
from conform import mirror, LID


@dataclass
class Pose:
    tag: str
    sha: str
    level: int
    neutral: np.ndarray
    action: np.ndarray
    tri: np.ndarray
    part: np.ndarray
    recipe: dict
    source_indices: np.ndarray


def performance(master, actions, level):
    from perform import change, setup
    from inspect_master import evaluated

    folder = HOME / valid(master)
    label = read(folder / "recipes.json")
    file = folder / SUBJECT.blend
    sha = digest(file)
    if sha != read(folder / "master.json")["sha256"]:
        raise ValueError("Stale master")
    src = HOME / valid(label["options"]["src"])
    with np.load(src / "basis.npz") as data:
        shift = [0.0, float(data["ground"]), 0.0]
        center = data["limit"][[474, 493]].mean(0)
    keys, rig, _, _, _ = setup(folder, level)
    neutral, t, r = evaluated(1)
    neutral = neutral + shift
    # Keep the whole neck, shoulders and cranium, consistently across poses.
    near = neutral[t, 1].max(1) > center[1] - 200.0
    t = t[near]
    r = r[near]
    marks = np.unique(t[r == 4])
    moving = (
        np.linalg.norm(
            neutral[marks] - shift - change(keys, {"jawOpen": 1.0})[marks], axis=1
        )
        > 0.05
    )
    # 1 skin, 2 sclera, 3 iris, 4 pupil, 5 upper, 6 lower, 7 tongue, 8 gum
    parts = np.array([1, 2, 3, 4, 5, 7, 8], dtype="u1")[r]
    parts[(r == 4) & np.isin(t[:, 0], marks[moving])] = 6
    ix, tri = np.unique(t, return_inverse=True)
    tri = tri.reshape(-1, 3)
    for k in actions:
        state = label["actions"][k]["controls"]
        p = change(keys, state)[ix] + shift
        yield k, Pose(master, sha, level, neutral[ix], p, tri, parts, state, ix)


def registered(plane, key, warp):
    rec = verify(key)
    obs, regions = observation(key, "portrait")
    size = rec["size"]
    readings = []
    with arrays(key, "portrait", "normal") as grad, arrays(
        key, "portrait", "pointmap"
    ) as field3:
        for ext in ("", "_flip"):
            readings.append(
                field(plane, warp, size, grad["normal" + ext], field3["pointmap" + ext])
            )
    rgb = plane.photo(np.asarray(proof(key)), warp)
    return readings, rgb


@dataclass
class Pair:
    name: str
    bearing: str
    row: dict
    camera: object
    plane: Plane
    regions: object
    reference: list
    rest: np.ndarray
    live: np.ndarray


def pairs(key, records="angles", *, reserve=False, angles=None, width=608):
    spec, data, cams = recorded(records)
    p = data["limit"]
    t = triangles(data["q"])
    anchor = p[[474, 493]].mean(0)
    eyes = np.array([p[i].mean(0) for i in [mirror()[LID], LID]])
    for n, row in observed(records, key, angles, check=reserve).items():
        cam = cams[n]
        pitch = row["pitch"]
        size = tuple(map(int, cam.size))
        stamp = (np.array(size) - 1) * 0.5
        plane = Plane(
            stamp,
            pitch,
            (width, round(width * size[1] / size[0])),
            pitch * size[0] * 0.91 / width,
        )
        frame = draw(cam, plane, p, t, np.ones(len(t), dtype="u1"))
        zones = head_regions(frame.sample(p, t), frame.hit >= 0, anchor, eyes)
        a, b = [
            registered(plane, j, v)
            for j, v in (
                (row["ref"], np.eye(2, 3)),
                (row["key"], np.array(row["warp"])),
            )
        ]
        yield Pair(key, n, row, cam, plane, zones, list(zip(a[0], b[0])), a[1], b[1])


def evaluate(pair, pose):
    frames = [
        draw(pair.camera, pair.plane, p, pose.tri, pose.part)
        for p in (pose.neutral, pose.action)
    ]
    model = [
        Reading(
            im.normal,
            im.depth,
            (im.part == 1) & (im.normal[:, :, 2] > 0.19),
            pair.plane.step,
        )
        for im in frames
    ]
    measured = delta(
        pair.plane,
        pair.reference,
        model,
        pair.regions.anchor,
        registration=max(0.2, pair.row["residual_px"][0] * pair.row["pitch"]),
    )
    return frames, measured
