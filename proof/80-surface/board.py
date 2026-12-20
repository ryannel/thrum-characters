"""Stage the same reviewed pixels for all ten views, then switch as a unit."""

from pathlib import Path
import sys

sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "78-depth"))
from publish_step import WEB, TITLES, update
from front import inputs, ROOT, read, save, np, cv2, Image, CACHE, sha, OUT
from depth.rays import digest
from depth.palette import decode
from stamp import run as stamp
from turnaround import capture
from hashlib import sha256


def plates(s):
    if s.close or s.old or s.target != "single":
        raise ValueError("Viewer requires one colour-approved atlas")
    views = {}
    sheet = s.raw["inputs"]["sheet"]
    with Image.open(s.fields / "depth.png") as depths:
        for index, (key, title) in enumerate(zip(s.ring, TITLES, strict=True)):
            record = s.raw["views"][key]
            src = s.native / (key + ".npz")
            if sha(src) != record["pack"]:
                raise ValueError("Different cell")
            with np.load(src) as data:
                rgb, dom, valid = data["normal"], data["domain"], data["valid"]
                if digest(rgb) != record["normal"]:
                    raise ValueError("Different normal crop")
            img = s.source(key)
            w, h = img.size
            if (w, h) != s.shape(key):
                raise ValueError("Different photo dimensions")
            raw = np.asarray(depths.crop(s.cells[index]["crop"]).convert("RGB"))
            coeff = s.reg["views"][key]["calibration"]
            z = decode(raw) * coeff["scale"] + coeff["bias"]
            lo, hi = np.percentile(z[dom & valid], [0.1, 99.9])
            depth = np.uint8(np.where(valid, np.clip((z - lo) * 218 / (hi - lo) + 24, 24, 242), 14))
            img.save(WEB / (key + "-photo.png"), compress_level=2)
            thumb = img.copy()
            thumb.thumbnail((320, 320), Image.Resampling.LANCZOS)
            thumb.save(WEB / (key + "-photo.jpg"), quality=96, subsampling=0)
            Image.fromarray(rgb).save(WEB / (key + "-normal.png"), compress_level=2)
            Image.fromarray(depth).save(WEB / (key + "-depth.png"), compress_level=2)
            edge = max(
                cv2.findContours(dom.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0],
                key=cv2.contourArea,
            )
            line = cv2.approxPolyDP(edge, 0.95, True).reshape(-1, 2).tolist()
            views[key] = dict(
                title=title if index else "Front",
                w=w,
                h=h,
                **s.camera(key).record(),
                edge=line,
                depth=[lo, hi],
                native=True,
                lossless=True,
                sheet=sheet,
                source=record["pack"],
            )
            print(key, "display ready", w, h, flush=True)
    save(WEB / "views.json", views)


def info(s):
    """Expose each registered input and the untouched generation, if distinct."""
    plates = {}
    sources = dict(
        sheet=capture.plate(s.atlas), normal=s.fields / "normal.png", depth=s.fields / "depth.png"
    )
    expected = dict(s.raw["inputs"])
    if s.variant == "clean":
        sources["raw"] = capture.plate(s.atlas / "generated")
        expected["raw"] = read(s.atlas / "sheet.json")["source"]
    for role, src in sources.items():
        content = src.read_bytes()
        code = sha256(content).hexdigest()
        if code != expected[role]:
            raise ValueError("Different " + role + " sheet")
        path = WEB / ("original-" + role + src.suffix)
        with Image.open(src) as im:
            w, h = im.size
        temp = path.with_suffix(".next")
        temp.write_bytes(content)
        temp.replace(path)
        plates[role] = dict(src=path.name, hash=code, width=w, height=h)
    cells = {name: cell["crop"] for name, cell in zip(s.ring, s.cells, strict=True)}
    return dict(
        person=s.name.title(),
        variant=s.variant,
        sourceLabel="Hybrid turntable · " + str(s.seed),
        sheet=s.raw["inputs"]["sheet"],
        plates=plates,
        rects=cells,
    )


def activate(s, *, default=False):
    doc = read(WEB / "steps.json")
    views = read(WEB / "views.json")
    if (
        len(views) != 10
        or tuple(views) != s.ring
        or not doc["steps"]
        or any(v["sheet"] != doc["sheet"] for v in views.values())
        or any(row.get("sheet") != doc["sheet"] for row in doc["steps"])
    ):
        raise ValueError("Mixed sources")
    root = ROOT / ".cache/surface80"
    from stages import sequence

    sequence(doc["steps"], doc["sheet"])
    trace = read(OUT / "capture-chain.json")
    if (
        trace["name"] != s.name
        or trace["originals"]["sheet"] != doc["sheet"]
        or tuple(trace["cells"]) != s.ring
        or any(v["displayMismatch"] for v in trace["cells"].values())
    ):
        raise ValueError("Verify the displayed pixels before making a source available")
    folder = root / "subjects"
    folder.mkdir(exist_ok=True)
    pointer = dict(path=str(WEB.relative_to(root)), sheet=doc["sheet"])

    def write(file):
        temp = file.with_suffix(".next")
        save(temp, pointer)
        temp.replace(file)

    slot = s.name + ("" if s.variant == "hybrid" else "~" + s.variant)
    write(folder / (slot + ".json"))
    if default or not (root / "active.json").exists():
        write(root / "active.json")


def first(s, *, register=True):
    stamp(s, continuous=True)
    card = read(CACHE / "corrected-card.json")
    card.update(
        title="1 image · Front",
        stage=1,
        used=["front"],
        sheet=s.raw["inputs"]["sheet"],
        description="The first cell of this turnaround sets the front. Rotating it reveals the areas still open.",
    )
    save(CACHE / "corrected-card.json", card)
    doc = read(WEB / "steps.json") if (WEB / "steps.json").exists() else {}
    if doc and (doc.get("sheet") != card["sheet"] or doc["steps"][0]["key"] != card["key"]):
        raise ValueError("Use a new snapshot directory for a different source or stamp")
    if not doc:
        plates(s)
    save(WEB / "new-steps.json", dict(doc, steps=doc.get("steps", [card]), **info(s)))
    (WEB / "new-steps.json").replace(WEB / "steps.json")
    # A front sample is complete here. The next job can be a ten-view
    # solve, a pair, or no solve at all.
    update("", "", current="Front sample", active=False)
    from trace_sheet import check

    check(s)
    if register:
        activate(s)


if __name__ == "__main__":
    s = inputs(sys.argv[1])
    if "--register" in sys.argv:
        activate(s)
    else:
        first(s, register="--stage" not in sys.argv)
