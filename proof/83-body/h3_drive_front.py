"""Offline checks for a user-selected Studio front. Keep the archived banks immutable."""
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlencode

import numpy as np

import h3_drive_plan as d


@contextmanager
def studio_source():
    """Only in the local, single-operation controller. Restore research paths on failure."""
    import h3_body
    import h3_capture_front
    import h3_capture_review
    import h3_local_relief
    import h3_review_detail
    import h3_sample_review
    sources = (h3_body, h3_capture_front, h3_capture_review, h3_local_relief,
               h3_review_detail, h3_sample_review)
    previous = [m.RAW for m in sources]
    try:
        for module in sources:
            module.RAW = d.HOME / "takes"
        yield
    finally:
        for module, raw in zip(sources, previous):
            module.RAW = raw


def inspect_offsets(cache, path, frame):
    """Prepare two ray-matched displays without mixing the measured depths into one."""
    import h3_body
    import h3_drive_residual
    from h3_capture_front import read_front
    name = frame["job"]
    with studio_source():
        spec = h3_body.describe(name, {name:d.pins(name)})
        v = read_front(spec, 1).view
        original = read_front(spec).view
    measured = layers(cache,path,frame,v)
    with np.load(path / "samples.npz", allow_pickle=False) as data:
        inspection = h3_drive_residual.publish(cache, measured, data, v, original)
    return measured, h3_drive_residual.link(inspection)


def layers(cache, path, frame, v):
    from h3_capture_fit import range_audit
    from h3_sample_audit import observations
    from h3_publish import bank

    record = d.read(path / "samples.json")
    if (frame["tiles"] != record["sha256"] or frame["source"] != record["plan"]["image"]
            or frame["maps"] != record["plan"]["maps"]):
        raise ValueError("Check offset source or observation")
    with np.load(path / "samples.npz", allow_pickle=False) as data:
        stats = range_audit(data, v)
        maps = observations(cache, SimpleNamespace(data=data,standard=v), stats, frame["source"])
    if stats["1"]["triangle"]["count"] != stats["4"]["triangle"]["count"]:
        raise ValueError("Check common rays before comparing depth offsets")
    keys = {}
    for count, label in (("1", "one"), ("4", "four")):
        row = maps["items"][label]
        title = "Sapiens2 · " + row["label"]
        error = stats[count]["triangle"]
        note = (f"{row['label']} · Median disagreement between depth slopes and predicted normals "
                f"is {error['median']:.2f}° on {error['count']:,} interior rays.")
        study = dict(view="front", angle=[0,0], guides=[], sampler=title,
                     prompt=row["note"]+" Depth slopes use a right and lower neighbour. "
                     "Both displays use one whole-frame normal prediction. Brighter depth is nearer.")
        copy = dict(frame, images=dict(row["images"], colour=frame["images"]["colour"]),
                    study=study, maps=frame["tiles"], note=note,
                    placement={k:frame["crop"] for k in row["images"]})
        report = dict(name="orla", role="h3-geometry", kind="body", h3Study=title,
                      geometryStudy=dict(method=title, colour=frame["source"], triangleGrid=[row["width"], row["height"]]),
                      inputs=dict(design=d.h3.DESIGN, source=frame["source"], samples=frame["tiles"]),
                      views=["Front"], frames=dict(Front=copy), stats=stats[count], finding=note)
        keys[count] = Path(cache.blob(bank.encode(report), "json")).stem
    menu = dict(schema=1, source=frame["source"], methods=list(keys.values()))
    return dict(keys=keys, index=Path(cache.blob(bank.encode(menu), "json")).stem,
                single=stats["1"]["triangle"], four=stats["4"]["triangle"])


def links(measured):
    from h3_publish import URL
    one, four = (measured["keys"][k] for k in ("1","4"))
    def compare(a, l, r):
        return URL+"&"+urlencode(dict(geometry=measured["index"],a=a,b=four,region="Face",l=l,r=r))
    return {"One vs four offsets":compare(one,"slope","slope"),
            "Four offsets vs normal":compare(four,"slope","normal")}


def kept_front(job):
    """The selected photograph, review, checks and all fields travel together."""
    import h3_drive_review as inspector
    row = d.selections().get("front")
    if (not row or job != row.get("job") or row["checks"] != list(inspector.CHECKS)
            or not row["note"].strip() or not d.JOB.fullmatch(job)):
        raise ValueError("Keep a covered front and record all five visual checks first")
    study = d.verified(job, maps=True)["study"]
    if study["view"] != "front" or study["size"] != list(d.h3.SIZE):
        raise ValueError("A full 47.6 MP front is required for the first hollow")
    if d.pins(job) != row["pins"]:
        raise ValueError("Restore the exact saved front and maps")
    measured = inspector.publish([job])
    if measured["key"] != row["review"] or measured["warning"]:
        raise ValueError("Check the selected front against its original review")
    return row


def build(job):
    """Export a front-only comparison. Never promote or append a camera."""
    import h3_body
    import h3_edge_checks
    import h3_sample_audit as audit
    import h3_sample_review as review
    from h3_realism_review import pupils, ruler
    from PIL import Image

    chosen = kept_front(job)
    directory = d.folder(job)
    archive, pins = chosen["review"], chosen["pins"]
    native = audit.read_build(audit.BANK, archive)["frames"]["Front"]
    if (native["job"] != job or native["source"] != pins["image.png"] or native["maps"] != pins["fields.npz"]
            or native.get("missed") or "focusEyes" not in native):
        raise ValueError("Check registration, pupil locations and missing windows")
    with Image.open(directory / "image.png") as original:
        x, y, spacing = ruler(pupils(original, native["focusEyes"]))
    with studio_source():
        spec = h3_body.describe(job, {job:pins})
        photo = review.read_front(spec)
        cache = audit.Cache(audit.HOME,False)
        frame = dict(review.frames_for(cache,[photo],review.HEIGHT)[0],used=True)
        evidence = dict(view=archive)
        methods = {k:review.front.build(cache,photo,frame,pins,evidence,k,archive)
                   for k in review.front.DEFAULTS}
        if "samples.json" in pins:
            record = d.read(directory / "samples.json")
            plan, token = record["plan"], pins["samples.npz"]
            if native.get("tiles") != token:
                raise ValueError("Check the registered Detail measurements")
            with np.load(directory / "samples.npz",allow_pickle=False) as data:
                solver = review.fit.OneFrame(spec,plan,review.fit.training_arrays(data,plan))
            review.add_measurements(cache,photo,frame,pins,evidence,archive,token,solver,methods,
                                    selected=("four","confirm"))
            pin = audit.assemble(solver,photo,methods,archive,token,plan,check=True,sample_dir=directory)
        else:
            report = dict(schema=1,subject="orla",studies=dict(orbitSelected=archive),
                          front=dict(archive=archive,job=job,order=list(methods),choice="joint",methods=methods))
            pin = dict(schema=1,archive=archive,run="joint",report=audit.sealed(audit.Cache(audit.BANK,False), report))
        checked = h3_edge_checks.attach(pin, photo, pins["image.png"])
        pin = checked["review"]
    if chosen != d.selections().get("front") or d.pins(job) != pins:
        raise ValueError("A different front was selected during the comparison")
    face = dict(x=round(x/d.h3.SIZE[0]-.5,7),y=round(y/d.h3.SIZE[1]-.5,7),
                z=round(min(12.,max(4.,1960/spacing)),2),region="head")
    urls = sculpt_links(pin,methods,face,checked["edges"])
    result = dict(pin=pin,job=job,inputs=pins,links=urls,face=face)
    d.put(directory / ("hollow-" + pin["report"] + ".json"), d.encode(result))
    return dict(links=urls,message="Checked the reloaded first hollow. The front is still open. No later camera was used.")


def sculpt_links(pin, methods, face, edges=None):
    # Receipts sort JSON keys. Restore the same camera argument order when reopening.
    face = dict(x=face["x"], y=face["y"], z=face["z"], region="head")
    run = pin["run"]
    selector = dict(walk=pin["report"],run=run)
    def link(**options):
        return "http://127.0.0.1:5204/sculpt/?"+urlencode(dict(selector,**options))
    baseline = "joint" if run == "confirm" else "previous"
    urls = {"Front and clay":link(), "Compare face":link(**face,before=1,versus=baseline),
            "Quality":link(**face,panel="quality",band=0,qa=methods[run]["quality"])}
    if edges:
        import h3_edge_checks
        urls.update(h3_edge_checks.link(pin, edges))
    return urls


def saved_hollow(job, archive):
    """Reopen a saved surface from the exact photo and fields, even after changing selections."""
    for file in sorted(d.folder(job).glob("hollow-*.json"), key=lambda f:f.stat().st_mtime, reverse=True):
        import h3_sample_audit as audit
        try:
            row = d.read(file)
            pin = row["pin"]
            if (row["job"] != job or pin["archive"] != archive or
                    file.stem != "hollow-" + pin["report"] or row["inputs"] != d.pins(job)):
                continue
            front = audit.read_build(audit.BANK, pin["report"])["front"]
            if (front["job"] != job or front["archive"] != archive or front["choice"] != pin["run"]
                    or front.get("samples") != row["inputs"].get("samples.npz")):
                continue
            for item in front["methods"].values():
                model = audit.read_build(audit.HOME, item["build"])
                mesh = audit.HOME / "review" / model["glb"]
                if (mesh.name != model["glb"] or d.h3.digest(mesh) != mesh.stem or
                        audit.read_build(audit.HOME, item["quality"])["report"] != archive):
                    raise ValueError("Check saved surface and quality report")
            links = sculpt_links(pin, front["methods"], row["face"], front.get("edges"))
            if links == row["links"]:
                return links
        except (OSError, KeyError, TypeError, ValueError):
            # An absent derived export must never prevent access to the original photo.
            continue
    return {}


def replay_control():
    """Publish the same comparison for the archived example without changing its review."""
    import h3_drive_review as book
    from h3_sample_review import start, BANK, Cache

    solver, _, _, token, _ = start("feather")
    cache = Cache(BANK, False)
    frame = book.assemble(cache, "feather48")
    frame["tiles"] = token
    measured = layers(cache, solver.folder / "samples", frame, solver.standard)
    saved = d.read(d.h3.HERE / "studio-offsets.json")
    if saved != dict(schema=1, source=frame["source"], samples=token, measurements=measured):
        raise ValueError("Check original Studio control, depth offsets or published comparisons")
    return links(measured)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", required=True, help="Rebuild the Studio comparison offline")
    parser.parse_args()
    for title, url in replay_control().items():
        print(title, url)
