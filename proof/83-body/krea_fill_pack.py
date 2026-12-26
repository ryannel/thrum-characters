"""Private original exports, human-readable settings, and shared viewer links."""

from zipfile import ZipFile, ZipInfo
from krea_camera import CAMERAS, VIEWS
from krea_fill import ROOT, INPUT
from krea_fill_plan import SETTINGS, TURNS, PILOTS, plan
from krea_fill_audit import photo, inspect, pilot, turns, gallery, small_marks
from PIL import Image
from krea_review import TARGET, PORTRAIT
from krea_flash_proof import rgb
from krea_heads import blocks
from krea_landmarks import CHECK, camera, measure
from krea_fiducials import fit, LABELS
from krea_repeat import VIEWS10
from krea_review import digest, bank
from krea_seed_checks import guard, overlay
from krea_seed_export import difference, present, verify_archive
from krea_switch import FIRST, ROOT as FIFTH
from krea_series import native
from krea_trial import link

LABEL = dict(zip(CAMERAS, VIEWS10, strict=True))
MARKS = {
    "front": [
        [294.5, 486],
        [470.5, 486],
        [259.5, 489],
        [338.5, 496],
        [428, 496],
        [508, 489],
        [357, 600.5],
        [406, 600.5],
        [306, 660],
        [459, 656],
    ],
    "quarter": [
        [161, 486],
        [285.5, 486],
        None,
        [190, 493],
        [255, 495],
        [321, 489],
        None,
        [207, 600.5],
        None,
        [267, 657],
    ],
    "rightquarter": [
        [480.5, 486],
        [605, 486],
        [446, 489],
        [512, 496],
        [578, 494],
        None,
        [556, 600.5],
        None,
        [496, 660],
        None,
    ],
    "lowleft": [
        None,
        [286, 281],
        None,
        None,
        [254, 311],
        [315, 269],
        None,
        [208.5, 357.5],
        None,
        [259, 382],
    ],
    "lowright": [
        [481, 279],
        None,
        [449, 268],
        [513, 311],
        None,
        None,
        [557, 357.5],
        None,
        [498, 382],
        None,
    ],
}


def prompt(name):
    graph = bank.read(photo(name).with_suffix(".json"))
    c = graph["sampler"]["inputs"]
    seed = c.get("noise_seed", c.get("seed"))
    lines = [f"Stock Krea 2 Turbo, seed {seed}, 768 x 960, 8 steps, Euler, simple"]
    if "initial" in graph:
        lines.append(
            "Text only. Use one continuous schedule. Add noise only at step 1."
        )
        for k in ("early", "continued", "sampler"):
            if k not in graph:
                continue
            d = graph[k]["inputs"]
            first = d["start_at_step"] + 1
            last = d["end_at_step"]
            span = f"Step {first}" if first == last else f"Steps {first} to {last}"
            lines.append(f"{span}, guidance {d['cfg']}")
            lines.append(graph[d["positive"][0]]["inputs"]["text"])
            negative = graph[d["negative"][0]]["inputs"].get("text")
            if negative:
                lines += ["Negative prompt", negative]
    else:
        lines.append(
            f"Community Anygles with calibrated pose, denoise {c['denoise']}, guidance {c['cfg']}"
        )
        lines.append(graph["positive"]["inputs"]["prompt"])
    return "\n\n".join(lines) + "\n"


def put(z, name, src, expected):
    if digest(src) != expected:
        raise ValueError("Check " + src.name)
    z.writestr(ZipInfo(name), src.read_bytes())


def original(z, n, r, directory=""):
    p = photo(n)
    put(z, directory + n + ".png", p, r["photo"])
    put(z, directory + n + ".json", p.with_suffix(".json"), r["graph"])
    z.writestr(ZipInfo(directory + n + ".txt"), prompt(n).encode())


def portraits():
    order = plan("looks")
    rows = inspect(list(order))
    key = gallery("707 final wording", {k: k for k in order}, rows)
    urls = {n: present(key, n) for n in order}
    if digest(TARGET) != PORTRAIT:
        raise ValueError("Check the original")
    with Image.open(TARGET) as im:
        target = small_marks(
            im.convert("RGB"),
            bank.read(FIRST / "series/casting.json")["concept"]["face"],
        )
    proof = bank.encode(dict(records=rows, key=key, urls=urls, targetMarks=target))
    dest = FIRST / "Orla-Krea-707-text.zip"
    with ZipFile(dest, "w") as z:
        z.writestr(ZipInfo("evidence.json"), proof)
        for n, r in rows.items():
            original(z, n, r)
    verify_archive(dest)
    (ROOT / "portraits.json").write_bytes(proof)


def samples():
    order = plan("pilots")
    rows = inspect(list(order))
    keys = {
        k: gallery(k + " test", {LABEL[v]: k + v for v in PILOTS}, rows)
        for k in SETTINGS
    }
    gain = {v: pilot(v) for v in PILOTS}
    data = bank.encode(dict(keys=keys, settings=SETTINGS, records=rows, gain=gain))
    (ROOT / "pilots-audit.json").write_bytes(data)


def observed(name, marks):
    p = photo(name)
    if p.with_suffix(".sent").exists():
        raise ValueError(name)
    marks.save(p, compress_level=4)
    return dict(photo=digest(p), size=list(marks.size))


def pose(marks):
    pilots = bank.read(ROOT / "pilots-audit.json")
    chosen = bank.read(ROOT / "chosen.json")["setting"]
    a, b = TURNS
    order = plan("turns")
    rows = inspect(list(order))
    keys = {
        k: gallery(k + " original", {LABEL[v]: k + v for v in CAMERAS}, rows)
        for k in TURNS
    }
    marks3d = fit(marks, {v: camera(v, (768, 960)) for v in CHECK})
    matched = turns()
    diff = {}
    observed_files = {}
    hand = {}
    spans = {}
    edge = {}
    for v in CAMERAS:
        g = []
        for k in (a, b):
            saved = bank.read(photo(k + v).with_suffix(".json"))
            if saved.pop("save")["inputs"]["filename_prefix"] != k + v:
                raise ValueError(v)
            g.append(saved)
        first, second = rows[a + v], rows[b + v]
        if (
            first["inputs"] != second["inputs"]
            or first["request"] == second["request"]
            or g[0] != g[1]
        ):
            raise ValueError(v)
        diff[v] = difference(photo(a + v), photo(b + v))
        if v in PILOTS:
            pilot_graph = bank.read(photo(chosen + v).with_suffix(".json"))
            pilot_graph.pop("save")
            pilot_graph["block"] = g[0]["block"]
            if pilot_graph != g[0]:
                raise ValueError("Only edge mask should change")
            edge[v] = difference(photo(a + v), photo(chosen + v))
        arr = rgb(photo(a + v))
        spans[v] = blocks(arr, guard(v, arr))
        if v in marks:
            n = "trace" + v
            observed_files[n] = observed(n, overlay(v, arr, marks, marks3d))
            hand[LABEL[v]] = n
    eyes = gallery("measured points", hand, observed_files)
    previous = bank.read(ROOT.parent / "trajectory" / "camera-proof.json")
    bodies = bank.read(FIFTH / "turn-audit.json")
    body = {}
    for v in CAMERAS:
        n = "oneabody" + v
        earlier = bodies["records"][n]
        if digest(FIFTH / (n + ".png")) != earlier["photo"]:
            raise ValueError(n)
        body[v] = dict(
            photo=earlier["photo"], box=[round(x * 768 / 5632) for x in native(v)]
        )
    urls = dict(
        review=link(
            bodies["keys"]["oneabody"], previous["keys"]["lockone"], "Fit", "Front"
        ),
        underside=link(
            bodies["keys"]["oneabody"], previous["keys"]["lockone"], "Fit", "Low L"
        ),
        quarter=link(previous["keys"]["lockone"], keys[a], "Fit", "L 45"),
        raw=present(keys[a], "Front"),
        front=link(previous["keys"]["redone"], keys[a], "Fit", "Front"),
        profile=link(previous["keys"]["lockone"], keys[a], "Fit", "Right"),
        low=link(keys[a], keys[b], "Fit", "Low R"),
        pair=link(keys[a], keys[b], "Fit", "Front"),
        lowL=link(keys[a], eyes, "Fit", "Low L"),
        lowR=link(keys[a], eyes, "Fit", "Low R"),
        gain=link(pilots["keys"]["unchanged"], pilots["keys"][chosen], "Fit", "Front"),
        body=link(bodies["keys"]["oneabody"], keys[a], "Fit", "Front"),
        bodyLow=link(bodies["keys"]["oneabody"], keys[a], "Fit", "Low L"),
        edge=link(pilots["keys"][chosen], keys[a], "Fit", "Right"),
    )
    automatic = measure("calibrated-707", {v: photo(a + v) for v in CHECK})
    data = dict(
        records=rows,
        chosen=chosen,
        keys=keys,
        pilots=pilots,
        angles={v: VIEWS[v] for v in CAMERAS},
        repeats=diff,
        edgeChange=edge,
        manual=marks,
        labels=LABELS,
        low=marks3d,
        landmarks=automatic,
        marks=observed_files,
        body=body,
        light=spans,
        matched=matched,
        urls=urls,
    )
    proof = bank.encode(data)
    dest = FIRST / "Orla-Krea-707-cameras.zip"
    with ZipFile(dest, "w") as z:
        z.writestr(ZipInfo("evidence.json"), proof)
        z.writestr(ZipInfo("README.txt"), README.encode())
        inputs = {}
        for n, r in {**rows, **pilots["records"]}.items():
            original(z, n, r, r["group"] + "/")
            inputs.update(r["inputs"])
        for n, s in sorted(inputs.items()):
            put(z, "conditioning/" + n, INPUT / n, s)
        for n, r in observed_files.items():
            put(z, "measurements/" + n + ".png", photo(n), r["photo"])
    verify_archive(dest)
    (ROOT / "pose-proof.json").write_bytes(proof)
    print(
        "Selected",
        chosen,
        "Matches",
        sum(v["identical"] for v in diff.values()),
        flush=True,
    )


README = """Original low-resolution camera trials. Private work in progress.

REJECTED for sculpting. Inspect the missing jaw and patch on the neck
in fillfirstquarter and fillsecondquarter. The pale crown on the front
and straight edge to the mark at the nape also appear on both runs.

The first run is fillfirst and the independent repeat is fillsecond.
All images inside these folders are unedited. Other named trials are
individual camera pilots. Each PNG includes an adjacent ComfyUI API
graph and its prompt. The required images for these graphs are in
conditioning. They include no earlier user-supplied reference. The
portrait roots were generated from text. The guide mixes the 707
smile and iris centres with the bare 606 lids, nose and head. Guidance
includes community Anygles, a fixed assumed 3-D pose, a spatial noise
mask and, where specified, a coarse lighting correction from a prior
control. The final pair tapers the mask outside the guide outline instead
of inside. The chosen pilot and a final frame are different tests. Only
the two final sets are repeats. See evidence.json for exact settings.

The measurements folder has annotated copies, with cyan hand placements
and orange predictions. The inferred shape and pigmentation cannot be
treated as recovered geometry, albedo or true normals. Check the nose,
nape, jaw and ears at native scale before using any region.
"""


if __name__ == "__main__":
    portraits()
    samples()
    pose(MARKS)
