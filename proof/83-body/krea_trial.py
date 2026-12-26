"""Rebuild both 10-camera A/B trials from the private archive. Never queues work."""

from functools import lru_cache
from urllib.parse import urlencode
from zipfile import ZipFile, ZipInfo
from PIL import Image
import numpy as np
from krea_camera import (
    HOME,
    INPUT,
    CAMERAS,
    VIEWS,
    project,
    read,
    source,
    mannequin,
    lock,
)
from krea_series import matched, native, export, OUT
from krea_repeat import VIEWS10, pair, group
from krea_review import URL, report, publish, digest, bank
from krea_consistency import silhouette, overlap
from krea_landmarks import direct, register_check

BODIES = ("cycle", "cycleb")
HEADS = ("detail", "newcut")


@lru_cache(maxsize=24)
def focus(view, width):
    """Use the same pose coordinates for both sides, including hidden hands."""
    xyz, tri, _ = mannequin()
    _, q, _ = project(view, False)
    k = width / 5632
    parts = source()[-1]

    def bounds(p, expand):
        center = (p.min(0)[:2] + p.max(0)[:2]) / 2
        span = np.ptp(p[:, :2], axis=0).max() * expand
        return np.round([*center, span], 2) * k

    hands = sorted(
        [bounds(q[tri[parts[t]]].reshape(-1, 3), 1.48) for t in ("Left", "Right")],
        key=lambda row: tuple(row),
    )
    feet = bounds(q[xyz[:, 1] < xyz[:, 1].min() + 1.35], 1.28)
    x, y, a, b = native(view)
    head = np.array([(x + a) / 2, (y + b) / 2, (b - y) * 1.02]) * k
    return {
        name: np.round(d, 1).tolist()
        for name, d in zip(("Face", "Hand", "Other hand", "Feet"), [head, *hands, feet])
    }


def link(a, b, region="Fit", angle="Front"):
    if angle not in VIEWS10:
        raise ValueError(angle)
    return URL + a + "&" + urlencode(dict(b=b, region=region, u=angle, v=angle))


def publish_group(name, names, rows):
    if len(names) != len(CAMERAS) or len(set(names)) != len(names):
        raise ValueError("Expected ten unique views")
    stats = {}
    for v, n in zip(CAMERAS, names):
        source = HOME / (n + ".png")
        row = rows[n]
        if digest(source) != row["photo"]:
            raise ValueError(n)
        with Image.open(source) as im:
            if list(im.size) != row["size"]:
                raise ValueError(n)
        stats[n] = dict(**row, focus=focus(v, row["size"][0]))
    return publish(name, dict(zip(VIEWS10, names)), stats)


def cached(name):
    events = bank.read(HOME / (name + ".history"))["status"]["messages"]
    return sorted(
        n for k, row in events if k == "execution_cached" for n in row["nodes"]
    )


def check_context(name, parent, view):
    with Image.open(INPUT / read(name)["start"]["inputs"]["image"]) as saved:
        original = saved.convert("RGB")
    with Image.open(HOME / (parent + ".png")) as im:
        box = tuple(np.array(native(view)) * im.width / 5632.0)
        crop = im.convert("RGB").resize(
            original.size, Image.Resampling.LANCZOS, box=box
        )
    if crop.tobytes() != original.tobytes():
        raise ValueError(f"{name} must begin at {parent}'s own camera")
    return parent


def compare(first, second):
    if (
        first.shape != second.shape
        or first.dtype != np.uint8
        or second.dtype != np.uint8
    ):
        raise ValueError("Non-matching canvases")
    delta = np.abs(first.astype("int16") - second)
    m, n = silhouette(first), silhouette(second)
    return dict(
        mean=round(float(delta.mean()), 6),
        maximum=int(delta.max()),
        foregroundMean=round(float(delta[m | n].mean()), 6),
        differentPixels=int(np.any(delta != 0, 2).sum()),
        over8=int(np.any(delta > 8, 2).sum()),
        silhouetteIoU=overlap(m, n),
    )


def summarise(records):
    rows = list(records.values())
    return dict(
        exact=sum(int(r["differentPixels"] == 0) for r in rows),
        count=len(rows),
        minIoU=min(r["silhouetteIoU"] for r in rows),
        maxMean=max(r["mean"] for r in rows),
        maxOver8=max(r["over8"] for r in rows),
    )


def trial(other=False):
    OUT.mkdir(exist_ok=True)
    root = BODIES[int(other)]
    head = HEADS[int(other)]
    raw = group(root)
    measurements = {}
    for p in (head, "re" + head):
        landmarks = direct(p)
        guide = register_check(p)
        measurements[p] = dict(
            original=landmarks, guide=guide, join=bank.read(OUT / (p + "-join.json"))
        )
    faces, paired, background = {}, {}, {}
    labels = ["matched" + ("b" if other else "") + suffix for suffix in ("", "again")]
    files = {}
    for v in CAMERAS:
        body = root + v
        rerun = root + "again" + v
        main = raw["records"][body]
        main["adapterCached"] = ["adapter" in cached(i) for i in [body, rerun]]
        # Control B repeated the first stored head crop. Count that as a
        # conditional repeat. It must not be called an end-to-end rerun.
        plus = head + v
        extra = "re" + head + v
        faces[v] = pair(plus, extra, allow_swap=not other)
        faces[v]["adapterCached"] = ["adapter" in cached(i) for i in (plus, extra)]
        faces[v]["context"] = [
            check_context(plus, body, v),
            check_context(extra, body if other else rerun, v),
        ]
        frames = []
        for i, k in enumerate(labels):
            data, join = matched(v, other, bool(i))
            name = k + v
            photo = export(name, data)
            frames.append(data)
            row = dict(photo=photo, join=join, size=list(data.shape[1::-1]))
            if v == "front":
                row["face"] = report(HOME / (name + ".png"))["face"]
            files[name] = row
        paired[v] = compare(*frames)
        if (paired[v]["differentPixels"] == 0) != (
            files[labels[0] + v]["photo"] == files[labels[1] + v]["photo"]
        ):
            raise ValueError("Pixels and file hashes disagree")
        background[v] = main
        print(v, main["identical"], faces[v]["identical"], paired[v], flush=True)
    full = [publish_group(k, [k + v for v in CAMERAS], files) for k in labels]
    summary = {
        name: summarise(series)
        for name, series in [
            ("body", background),
            ("head", faces),
            ("assembled", paired),
        ]
    }
    result = dict(
        body=raw,
        head=faces,
        assembled=paired,
        files=files,
        measurements=measurements,
        summary=summary,
        keys=full,
        url=link(*full),
        conditionalHeadRepeat=other,
    )
    (OUT / (root + "-trial.json")).write_bytes(bank.encode(result))
    print(root, summary, flush=True)
    return result


NOTES = """Krea 2 Turbo · independent camera and replay checks

Rejected research trial. B invents frontal features on the two overhead
views. Its joined images preserve this failure for comparison. Discard these
as shape references, even when two runs agree.

Each folder has ten individual cameras. 01 and 02 are separate sampling runs.
The body files are raw outputs. The head files are independent Krea requests
conditioned on a crop of that same camera and the common front. The assembled
files use a feathered join at body resolution. They have no subsequent skin,
colour or tile work. The separate large Orla references use those extra stages.

Both adults share the same Open hands pose guide including its proportions.
A is the Ciara interpretation. B is an unrelated transfer control. B loses
its likeness in the raw body frames. The B head rerun reuses its first body
crop, so it only tests conditional repeatability. A starts the head rerun
from the body rerun. Technical limits include changes in garment boundaries,
small joints and landmarks in the tilted views. Keep this study private.

evidence.json gives pixel errors, silhouette overlap, guides, input hashes,
viewer keys and landmark estimates. The named graph and image files use
matching basenames. All images here are separate PNGs. Model weights and
credentials are excluded. Review is offline. Executing a graph may cost money.
"""


def package(a, b):
    people = [("A-Orla", a), ("B-Control-Rejected", b)]
    result = dict(
        cameras=VIEWS10,
        angles={v: VIEWS[v] for v in CAMERAS},
        subjects={key: data for key, data in people},
        models=lock(),
        comparison=link(a["keys"][0], b["keys"][0]),
    )
    evidence = bank.encode(result)
    (OUT / "trials.json").write_bytes(evidence)
    path = HOME / "Krea-mixed-queue-trial.zip"
    used = set()
    with ZipFile(path, "w") as z:

        def add(key, content):
            z.writestr(ZipInfo(key), content)

        add("README.txt", NOTES.encode())
        add("evidence.json", evidence)
        for k, (label, record) in enumerate(people):
            for i in range(2):
                run = f"{label}/{i + 1:02}"
                second = "again" if i else ""
                body = BODIES[k] + second
                head = ("re" if i else "") + HEADS[k]
                combined = "matched" + ("b" if k else "") + second
                for j, v in enumerate(CAMERAS, 1):
                    for folder, prefix in (
                        ("body", body),
                        ("head", head),
                        ("assembled", combined),
                    ):
                        name = prefix + v
                        add(
                            f"{run}/{folder}/{j:02}-{name}.png",
                            (HOME / (name + ".png")).read_bytes(),
                        )
                        if folder != "assembled":
                            add(
                                "graphs/" + name + ".json",
                                (HOME / (name + ".json")).read_bytes(),
                            )
                            for node in read(name).values():
                                if node["class_type"] == "LoadImage":
                                    used.add(node["inputs"]["image"])
        for f in sorted(used):
            add("inputs/" + f, (INPUT / f).read_bytes())
    with ZipFile(path) as z:
        if len(set(z.namelist())) != len(z.namelist()) or z.testzip() is not None:
            raise ValueError("Corrupt archive")
    print(path, digest(path))
    return result


if __name__ == "__main__":
    package(trial(), trial(True))
