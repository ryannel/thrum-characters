"""Verify every visible comparison against the same three original files."""

from pathlib import Path
import sys

sys.path.insert(1, str(Path(__file__).resolve().parents[1] / "78-depth"))
from contextlib import ExitStack
from board import *
from atlas import approved
from stages import sequence
from multifit import depth_axis


def check(s, *, install=False):
    if s.target != "single" or s.old or s.close:
        raise ValueError("Expected a reviewed single sheet")
    doc = read(WEB / "steps.json")
    views = read(WEB / "views.json")
    if tuple(views) != s.ring or len(views) != 10:
        raise ValueError("Incomplete series")
    doc_in = s.raw["inputs"]
    review = read(CACHE / "source.json")["review"]
    plate, portrait = approved(s.name, s.seed, review, s.variant)
    cond = read(plate.parent / "sheet.json")
    if (
        cond["inputs"] != {portrait.name: sha(portrait)}
        or sha(plate) != doc["sheet"]
        or doc["sheet"] != doc_in["sheet"]
        or cond["config"]["seed"] != int(s.seed)
    ):
        raise ValueError("Unexpected conditioning reference")
    sequence(doc["steps"], doc["sheet"])
    report = dict(
        name=s.name, seed=s.seed, conditioning=cond["inputs"], review=review, originals={}, cells={}
    )
    if s.variant == "clean":
        from atlas import confirm_skin

        confirm_skin(s.name, s.seed, review, s.variant, plate)
        item = doc["plates"]["raw"]
        original = capture.plate(s.atlas / "generated")
        if (
            item["hash"] != cond["source"]
            or sha(WEB / item["src"]) != cond["source"]
            or sha(original) != cond["source"]
        ):
            raise ValueError("Different original turnaround")
        report["originals"]["raw"] = item["hash"]
        report["preparation"] = dict(
            process=cond["process"], program=cond["program"], review=cond["review"]
        )
    with ExitStack() as stack:
        source = {}
        for role in ("sheet", "depth", "normal"):
            item = doc["plates"][role]
            path = WEB / item["src"]
            if item["hash"] != doc_in[role] or sha(path) != doc_in[role]:
                raise ValueError("Original file is not the registered source")
            report["originals"][role] = doc_in[role]
            source[role] = stack.enter_context(Image.open(path))
        for key, cell in zip(s.ring, s.cells, strict=True):
            view = views[key]
            if view["sheet"] != doc["sheet"] or cell["crop"] != doc["rects"][key]:
                raise ValueError("Sheet or crop changed")
            rgb, dep, norm = [
                np.asarray(im.crop(cell["crop"]).convert("RGB")) for im in source.values()
            ]
            cal = s.reg["views"][key]["calibration"]
            name = WEB / (key + "-photo.png")
            if install and not view.get("lossless"):
                Image.fromarray(rgb).save(name, compress_level=2)
                view["lossless"] = True
            if not view.get("lossless") or not np.array_equal(np.array(Image.open(name)), rgb):
                raise ValueError("Different photo pixels for " + key)
            rec = s.raw["views"][key]
            if sha(s.native / (key + ".npz")) != rec["pack"] or view["source"] != rec["pack"]:
                raise ValueError("Different positions or native map")
            with np.load(s.native / (key + ".npz")) as file:
                mask, z, stored = file["valid"], file["z"], file["normal"]
            if not (
                np.array_equal(depth_axis(dep) * cal["scale"] + cal["bias"], z)
                and np.array_equal(norm, stored)
                and digest(norm) == rec["normal"]
            ):
                raise ValueError("Different geometry pixels for " + key)
            if not np.array_equal(np.array(Image.open(WEB / (key + "-normal.png"))), norm):
                raise ValueError("Different displayed normals")
            lo, hi = np.asarray(view["depth"], dtype=np.float64)
            val = decode(dep) * cal["scale"] + cal["bias"]
            preview = np.uint8(
                np.where(mask, np.clip((val - lo) * 218 / (hi - lo) + 24, 24, 242), 14)
            )
            if not np.array_equal(np.array(Image.open(WEB / (key + "-depth.png"))), preview):
                raise ValueError("Displayed depth differs from the decoded reference for " + key)
            report["cells"][key] = dict(
                crop=cell["crop"],
                colour=digest(rgb),
                depth=digest(dep),
                normal=digest(norm),
                decoded=digest(val),
                source=rec["pack"],
                displayMismatch=0,
            )
            print(key, "all three pixel checks passed")
    if install:
        save(WEB / "new-views.json", views)
        (WEB / "new-views.json").replace(WEB / "views.json")
        update("", "", current=doc["current"], active=doc["active"])
    save(OUT / "capture-chain.json", report)


if __name__ == "__main__":
    check(inputs(sys.argv[1]), install="--install" in sys.argv)
