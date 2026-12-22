"""Private, read-only viewer. Each named route serves one explicitly registered reference set."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from functools import lru_cache
from hashlib import sha256
from urllib.parse import urlsplit
import json, mimetypes, re, shutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BANK = ROOT / ".cache/surface80"
THREE = ROOT / "node_modules/three"
FILES = {
    "/": HERE / "index.html",
    "/live.js": HERE / "live.js",
    "/compare/": HERE / "compare.html",
    "/compare.js": HERE / "compare.js",
    "/people.js": HERE / "people.js",
    "/three.module.js": THREE / "build/three.module.min.js",
    "/three.core.min.js": THREE / "build/three.core.min.js",
    "/controls.js": THREE / "examples/jsm/controls/OrbitControls.js",
}
FILES.update({
    "/motion/": HERE / "motion.html",
    "/motion.js": HERE / "motion.js",
    "/motion.css": HERE / "motion.css",
})
for library in ("loaders/GLTFLoader", "controls/OrbitControls", "utils/BufferGeometryUtils",
                "utils/SkeletonUtils"):
    FILES["/addons/" + library + ".js"] = THREE / "examples/jsm" / (library + ".js")
for module in "studio materials oral cornea ocular lash beard assets performance poses".split():
    FILES["/web/" + module + ".js"] = ROOT / "web" / (module + ".js")

# Subject-independent review records are addressed by content, never by a
# user-supplied path. Nothing in inputs, work or the rest of the cache is served.
SCULPT = ROOT / ".cache/sculpt81/review"
for item in ("index.html", "review.css", "review.js", "state.js", "overlay.js", "guide.js",
             "scene.js", "workspace.css", "workspace.js", "walk.js"):
    FILES["/sculpt/" + ("" if item == "index.html" else item)] = HERE.parent / "81-sculpt" / item


REFERENCES = ROOT / ".cache/references82/review"
for item in ("index.html", "reference.css", "reference.js", "state.js"):
    FILES["/references/" + ("" if item == "index.html" else item)] = HERE.parent / "82-references" / item


def active_projects():
    """Only explicit published turns can be a workspace. Never sort solver scratch by date."""
    catalog = REFERENCES / "catalog.json"
    if not catalog.is_file() or catalog.is_symlink():
        return []
    projects = []
    for who, studies in json.loads(catalog.read_bytes()).items():
        turn = studies.get("h3-orbitSelected", {})
        report = turn.get("locks", "")
        if not isinstance(report, str) or not re.fullmatch(r"[a-f0-9]{64}", report):
            continue
        projects.append(dict(name=who, report=report))
    return projects


def with_edges(pin, selection, book):
    """Prefer a measured copy only when every other field is unchanged."""
    path = pin.with_name("feather-edges.json")
    if not path.is_file() or path.is_symlink():
        return selection
    data = json.loads(path.read_bytes())
    key = data.get("review", {}).get("report")
    edges = data.get("edges", {})
    if (not isinstance(key, str) or not re.fullmatch(r"[a-f0-9]{64}", key)
            or data.get("parent") != selection["report"] or data["review"] != dict(selection, report=key)
            or edges.get("source") != book["front"]["sensors"]["source"]):
        return selection
    saved = REFERENCES / (key + ".json")
    if not saved.is_file() or saved.is_symlink():
        return selection
    raw = saved.read_bytes()
    if (sha256(raw).hexdigest() != key
            or json.loads(raw) != dict(book, front=dict(book["front"], edges=edges))):
        return selection
    return data["review"]


def checked_json(folder, key):
    """Only take data from a local content-addressed review record."""
    if not isinstance(key, str) or not re.fullmatch(r"[a-f0-9]{64}", key):
        return {}
    path = folder / (key + ".json")
    if not path.is_file() or path.is_symlink():
        return {}
    raw = path.read_bytes()
    return json.loads(raw) if sha256(raw).hexdigest() == key else {}


def front_menu(folder, entry, book):
    """A short explicit menu for the same body, exposure and measurement bundle.

    A partial installation must retain usable older comparisons. Neither file
    timestamps nor solver scratch can change the selection.
    """
    menu = folder / "front-menu.json"
    original = book["front"]
    if not menu.is_file() or menu.is_symlink() or not original.get("samples"):
        return entry
    options = []
    for option in json.loads(menu.read_bytes()):
        name = option.get("file")
        if not isinstance(name, str) or not re.fullmatch(r"[a-z][a-z0-9-]+",name):
            continue
        path = folder / (name + ".json")
        if path.is_symlink() or not path.is_file():
            continue
        data = json.loads(path.read_bytes())
        key, run, versus = data.get("report"),data.get("choice"),option.get("compare")
        if (data.get("schema")!=1 or data.get("source")!=original["sensors"]["source"]
                or data.get("samples")!=original["samples"] or run==versus
                or not all(isinstance(k,str) and re.fullmatch(r"[a-z][a-z0-9-]*",k) for k in (run,versus))
                or not isinstance(option.get("label"),str) or not option["label"]):
            continue
        report = checked_json(REFERENCES,key)
        study = report.get("front",{})
        if (report.get("subject")!=book["subject"] or study.get("choice")!=run
                or any(study.get(k)!=original.get(k) for k in ("job","archive","samples"))
                or study.get("sensors",{}).get("source")!=data["source"]
                or not {run,versus,"previous"}<=set(study.get("methods",{}))
                or set(study["methods"])!=set(data.get("methods",{}))):
            continue
        def usable(method):
            row = study["methods"][method]
            proof = data["methods"][method]
            if (row.get("build")!=proof.get("build") or study.get("balance",{}).get(method,{}).get("mesh")!=proof.get("mesh")
                    or not re.fullmatch(r"[a-f0-9]{64}\.glb",str(proof.get("mesh")))):
                return False
            mesh = SCULPT / proof["mesh"]
            saved = checked_json(SCULPT,row.get("build"))
            return (saved.get("glb")==proof["mesh"] and mesh.is_file() and not mesh.is_symlink()
                    and bool(checked_json(SCULPT,row.get("quality"))))
        if not all(usable(k) for k in study["methods"]):
            continue
        options.append(dict(report=key,run=run,compare=versus,label=option["label"],
                            quality=study["methods"][run]["quality"]))
    if not options:
        return entry
    return dict(**{k:options[0][k] for k in ("report","run","compare")},studies=options)


def attach_front(projects, *, revised=False):
    """Prefer the measured single exposure when its private files are installed."""
    pin = HERE.parent / "83-body" / ("feather-relief.json" if revised else "front-selection.json")
    if not pin.is_file() or pin.is_symlink():
        return
    data = json.loads(pin.read_bytes())
    q = data.get("review", {})
    key, run = q.get("report"), q.get("run")
    if (q.get("schema") != 1 or not isinstance(key, str) or not re.fullmatch(r"[a-f0-9]{64}", key)
            or not isinstance(run, str) or not re.fullmatch(r"[a-z][a-z0-9-]*", run)):
        return
    path = REFERENCES / (key + ".json")
    if not path.is_file() or path.is_symlink():
        return
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != key:
        return
    book = json.loads(raw)
    front = book.get("front", {})
    if (front.get("archive") != q.get("archive") or front.get("choice") != run
            or run not in front.get("methods", {})):
        return
    entry = {"report": key, "run": run}
    if revised:
        # A registered single front uses a different photo from the ten-step turn.
        if (front.get("relief") != {k: v for k, v in data.items() if k != "review"}
                or not data.get("image") or data["image"] != front.get("sensors", {}).get("source")
                or book.get("studies", {}).get("orbitSelected") != q.get("archive")
                or "joint" not in front["methods"] or run != "confirm"):
            return
        entry["compare"] = "joint"
        entry["report"] = with_edges(pin, q, book)["report"]
        entry = front_menu(pin.parent,entry,book)
    elif front.get("consistency") != data.get("rows") or not data.get("rows"):
        return
    for project in projects:
        if (revised or project["report"] == q["archive"]) and project["name"] == book.get("subject"):
            project["front"] = entry


def study_keys():
    """Keep guide links pinned to the measured study, even after newer runs."""
    result = {"projects": active_projects()}
    attach_front(result["projects"])
    attach_front(result["projects"], revised=True)
    # A separate, optional map package. Older and public replays can work
    # without these diagnostics. Shared links pin the exact package used.
    pin = HERE.parent / "83-body/orbit-quality.json"
    if pin.is_file() and not pin.is_symlink():
        q = json.loads(pin.read_bytes())
        key = q.get("quality")
        if (q.get("schema") == 1 and q.get("run") == "ten" and
                isinstance(key, str) and re.fullmatch(r"[a-f0-9]{64}", key) and
                any(p["report"] == q.get("report") for p in result["projects"])):
            path = SCULPT / (key + ".json")
            if path.is_file() and not path.is_symlink() and sha256(path.read_bytes()).hexdigest() == key:
                result["quality"] = q
    for report in ("trials", "withheld", "control"):
        path = HERE.parent / "81-sculpt" / (report + ".json")
        if path.is_file():
            result[report] = {
                name: {stage: info["key"] for stage, info in row["stages"].items()}
                for name, row in json.loads(path.read_bytes()).items()
            }
    return result


def sculpt_catalog():
    """Derive the picker from verified manifests, including older study builds."""
    catalog = []
    for path in sorted((SCULPT / "catalog").glob("*.json"),
                       key=lambda p: (p.stat().st_mtime_ns, p.name), reverse=True):
        if not re.fullmatch(r"[a-f0-9]{64}", path.stem):
            continue
        record = SCULPT / path.name
        if record.is_symlink() or not record.is_file():
            continue
        data = record.read_bytes()
        if sha256(data).hexdigest() != path.stem:
            continue
        doc = json.loads(data)
        row = {k: doc[k] for k in ("subject", "title", "task", "stage", "label",
                                  "registration", "calibration", "glb", "step")}
        row.update(key=path.stem, absolute=doc.get("absolute", False),
                   outlineOnly=doc.get("outlineOnly", False),
                   fitCount=sum(f["used"] for f in doc["frames"]),
                   views=len(doc["frames"]))
        catalog.append(row)
    return catalog


VIEWS = (
    "front",
    "left45",
    "left",
    "left135",
    "rear",
    "right135",
    "right",
    "right45",
    "above",
    "below",
)


def subjects():
    result = {}
    for file in sorted((BANK / "subjects").glob("*.json")):
        name, mark, variant = file.stem.partition("~")
        if not name.replace("-", "").replace("_", "").isalnum():
            continue
        if mark and not variant.replace("-", "").isalnum():
            continue
        row = json.loads(file.read_text())
        folder = (BANK / row["path"]).resolve()
        expected = (BANK / "sheets" / name).resolve()
        if folder.name != "live" or folder.parent.parent != expected or BANK not in folder.parents:
            continue
        src = json.loads((folder.parent / "source.json").read_text())
        if (
            row["sheet"] == src["sheet"]
            and src["name"] == name
            and (variant or "hybrid") == src.get("variant", "hybrid")
        ):
            result[file.stem] = (folder, src["sheet"])
    return result


def current():
    # The selector is written locally, never supplied by a URL.
    pointer = BANK / "active.json"
    if not pointer.exists():
        return BANK / "live"
    info = json.loads(pointer.read_text())
    target = (BANK / info["path"]).resolve()
    if target.name != "live" or BANK not in target.parents:
        raise ValueError("Invalid snapshot")
    return target


@lru_cache(maxsize=32)
def _summary(path, inode, modified, size):
    # Avoid parsing millions of inspection coordinates on every thumbnail,
    # poll and WebGL fetch. Files are replaced atomically by the publisher.
    data = json.loads(path.read_bytes())
    doc = {k: v for k, v in data.items() if k != "steps"}
    doc["steps"] = [
        dict({k: v for k, v in item.items() if k not in ("review", "inspections", "cameras")},
             cameraHash=sha256(json.dumps(item.get("cameras"), sort_keys=True).encode()).hexdigest())
        for item in data["steps"]
    ]
    return doc


def summary(path):
    stat = path.stat()
    return _summary(path, stat.st_ino, stat.st_mtime_ns, stat.st_size)


def append_finish(series, addition):
    """Attach an optional refinement to exactly its parent in the live history.

    The numeric index is solely for navigation. Both fits used ten cameras.
    A new source or solver invalidates this pointer without rewriting history.
    """
    if len(addition.get("steps", [])) != 1 or not series.get("steps"):
        return series
    base = series["steps"][-1]
    result = addition["steps"][0]
    if not (
        result.get("refined")
        and base.get("stage") == result.get("stage") == len(result.get("used", [])) == 10
        and base["key"] == result["parentKey"]
        and base["solverKey"] == result["parentSolver"]
        and series["sheet"] == addition["sheet"] == base["sheet"] == result["sheet"]
        and base["used"] == result["used"]
        and base.get("cameras") == result.get("cameras")
        and base.get("cameraHash") == result.get("cameraHash")
        and base.get("range") == result.get("range")
        and result.get("neutralGlb", {}).get("viewerMesh") == result.get("key")
        and result["key"] != base["key"]
        and set(result.get("changes", {})) == set(base["used"])
        and all(change["previous"] == base["key"] and change["current"] == result["key"]
                for change in result["changes"].values())
    ):
        return series
    stage = dict(result, stage=base["stage"] + 1)
    return dict(series, steps=[*series["steps"], stage],
                updated=max(series["updated"], addition["updated"]))


def turn_hints(folder, series, *, full):
    """Only attach review rectangles to the exact measured export."""
    from datetime import datetime, timezone
    updated = series["updated"]
    for row in series["steps"]:
        key = row.get("key", "")
        if len(key) != 16 or any(c not in "0123456789abcdef" for c in key):
            continue
        path = folder / (key + ".turns.json")
        if not path.is_file():
            continue
        stamp = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()
        updated = max(updated, stamp)
        if not full:
            continue
        data = json.loads(path.read_bytes())
        if not (
            data["export"] == row["key"]
            and data["sheet"] == series["sheet"] == row["sheet"]
            and data["solver"] == row.get("solverKey")
            and data["glb"] == row.get("neutralGlb", {}).get("sha256")
        ):
            continue
        for view, focus in data["views"].items():
            entry = row.get("inspections", {}).get(view)
            if entry is None or entry.get("view") != view:
                continue
            entry["turnStepMm"] = data["turnStepMm"]
            for field in ("ridges", "flattened"):
                entry["focus"][field] = focus[field]
    return dict(series, updated=updated)


def trial_key(folder, sheet, *, earlier=False, candidate=False):
    """Offer the other side of a checked comparison at its original calibration."""
    link = folder / ("candidate-steps.json" if candidate else "trial-steps.json")
    work = folder / "work-steps.json"
    if not (link.is_file() and work.is_file()):
        return None
    doc = summary(link)
    match = doc.get("matchedTrial")
    if not match or doc.get("sheet") != sheet or len(doc["steps"]) != 2:
        return None
    old, new = doc["steps"]
    series = history(work)
    if not series["steps"] or series["sheet"] != sheet:
        return None
    current = series["steps"][-1]
    reference, other = (new, old) if earlier else (old, new)
    if not (
        old.get("previous") and new.get("trial")
        and match.get("before") == old.get("key")
        and match.get("after") == new.get("key")
        and reference.get("key") == current.get("key") != other.get("key")
        and (not earlier or (
            current.get("neutralGlb", {}).get("viewerMesh") == current.get("key")
            and old.get("neutralGlb", {}).get("viewerMesh") == old.get("key")
        ))
        and len(match.get("checked", [])) == 10
        and match["checked"] == new.get("used")
        and new.get("neutralGlb", {}).get("viewerMesh") == new.get("key")
        and old.get("calibration") == new.get("calibration")
        and (current.get("calibration") == old.get("calibration") or (
            earlier and new.get("generationCalibration")
            and new["generationCalibration"] == current.get("calibration")
        ))
        and all(current.get(k) == old.get(k) == new.get(k)
                for k in ("used", "sheet", "range", "cameraHash"))
    ):
        return None
    return other["key"]


def history(path, *, full=False):
    """Summary and full requests use the same parent selection."""
    read = (lambda p: json.loads(p.read_bytes())) if full else summary
    series = read(path)
    if path.name == "work-steps.json":
        pointer = path.with_name("refined.json")
        if pointer.is_file():
            series = append_finish(series, read(pointer))
        return turn_hints(path.parent, series, full=full)
    if path.name == "first-steps.json":
        return turn_hints(path.parent, series, full=full)
    return series


def summary_fields(web, sheet):
    data = summary(web / "steps.json")
    rows = [s for s in data["steps"] if not s.get("previous")]
    if data["sheet"] != sheet or any(r["sheet"] != sheet for r in rows):
        raise ValueError("Mixed reference sheets")
    return dict(
        stage=rows[-1]["stage"] if rows else 0,
        ready=any(s["stage"] == 2 and s.get("frontFixed") for s in rows),
        updated=data.get("updated"),
    )


def routes(web, control=False, work=False, *, trial=False, first=False, candidate=False):
    listed = FILES.copy()
    for name in (
        "steps.json",
        "views.json",
        "original-sheet.jpg",
        "original-sheet.png",
        "original-normal.png",
        "original-depth.png",
        "original-raw.jpg",
        "original-raw.png",
    ):
        listed["/" + name] = web / name
    for key in VIEWS:
        for ext in ("photo.jpg", "normal.jpg", "depth.jpg", "normal.png", "depth.png", "photo.png"):
            file = key + "-" + ext
            listed["/" + file] = web / file
    if web == BANK / "live":
        listed.update(
            {
                "/front-source.png": ROOT / "sources/orla/depth.png",
                "/front-normals.png": web / "front-match.png",
                "/front-before.png": web / "front-before.png",
                "/front-corrected.png": web / "front-corrected.png",
            }
        )
    if control:
        for name in ("views.json", "steps.json"):
            listed["/" + name] = web / ("control-" + name)
    if work:
        mode = "first" if first else "candidate" if candidate else "trial" if trial else "work"
        listed["/steps.json"] = web / (mode + "-steps.json")
    for rec in history(listed["/steps.json"])["steps"]:
        key = rec["key"]
        if len(key) != 16 or not key.isalnum():
            raise ValueError("Invalid export id")
        for ext in (".bin", ".ao"):
            listed["/" + key + ext] = web / (key + ext)
        if work:
            for delta in rec.get("changes", {}).values():
                name = delta.get("image", "")
                if (name.endswith(".delta.png") and len(name)==26
                        and all(c in "0123456789abcdef" for c in name[:16])):
                    listed["/" + name] = web / name
    return listed


class ReviewServer(ThreadingHTTPServer):
    # The browser requests thumbnail strips, geometry and record JSON together.
    request_queue_size = 64


class Request(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def metadata(self, value):
        data = json.dumps(value, separators=(",", ":")).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "private, no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/sculpt/catalog.json":
            return self.metadata(sculpt_catalog())
        if path == "/sculpt/study.json":
            return self.metadata(study_keys())
        if path == "/references/catalog.json":
            index = REFERENCES / "catalog.json"
            if not index.is_file() or index.is_symlink():
                return self.send_error(404)
            return self.metadata(json.loads(index.read_bytes()))
        if path.startswith(("/sculpt/data/", "/references/data/")):
            references = path.startswith("/references/")
            pattern = (r"/references/data/([0-9a-f]{64})\.(json|png|jpg)" if references
                       else r"/sculpt/data/([0-9a-f]{64})\.(json|png|glb)")
            match = re.fullmatch(pattern, path)
            if not match:
                return self.send_error(404)
            target = (REFERENCES if references else SCULPT) / path.split("/")[-1]
            if not target.is_file() or target.is_symlink():
                return self.send_error(404)
            payload = target.read_bytes()
            if sha256(payload).hexdigest() != match[1]:
                return self.send_error(409, "Review checksum mismatch")
            self.send_response(200)
            self.send_header("Content-Type", mimetypes.guess_type(target)[0] or "application/octet-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "private, no-store")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.end_headers()
            try:
                self.wfile.write(payload)
            except (BrokenPipeError, ConnectionResetError):
                pass
            return
        if path == "/people.json":
            current_folder = current()
            data = json.dumps(
                [
                    dict(
                        id=name,
                        title=name.partition("~")[0].title(),
                        sheet=sheet,
                        group=name.partition("~")[0],
                        variant=name.partition("~")[2] or "hybrid",
                        default=folder == current_folder,
                        control=(folder / "control-steps.json").exists(),
                        surface=(folder / "work-steps.json").is_file(),
                        first=(folder / "first-steps.json").is_file(),
                        trial=trial_key(folder, sheet),
                        candidate=trial_key(folder, sheet, candidate=True),
                        earlierTrial=trial_key(folder, sheet, earlier=True),
                        workUpdated=(history(folder / "work-steps.json").get("updated")
                                     if (folder / "work-steps.json").is_file() else None),
                        **summary_fields(folder, sheet),
                    )
                    for name, (folder, sheet) in sorted(
                        subjects().items(), key=lambda item: item[1][0] != current_folder
                    )
                ]
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "private, no-store")
            self.end_headers()
            self.wfile.write(data)
            return
        if path == "/cast.json" or path.startswith("/characters/"):
            from motion_assets import cast
            exports = list(cast(subjects()))
            if path == "/cast.json":
                return self.metadata({k: row for k,row,_ in exports})
            file = next((files[k] for name,_,files in exports for k in files
                         if path == f"/characters/{name}/{k}"), None)
        elif path.startswith(("/people/", "/control/", "/work/", "/trial/", "/candidate/", "/first/")):
            _, mode, name, *parts = path.split("/")
            sep = bool(parts)
            resource = "/".join(parts)
            item = subjects().get(name)
            if not item or not sep:
                return self.send_error(404)
            folder, code = item
            control = mode == "control"
            work = mode in ("work","trial","first","candidate")
            prefix = mode+"-" if control or work else ""
            requested = folder / (prefix + "steps.json")
            if not requested.is_file():
                return self.send_error(404)
            series = history(requested)
            if series["sheet"] != code:
                return self.send_error(409)
            if resource == "version.json":
                return self.metadata({"updated": series.get("updated")})
            if resource == "summary.json":
                return self.metadata(series)
            if mode in ("work","first") and resource == "steps.json":
                return self.metadata(history(requested, full=True))
            file = routes(folder, control, work, trial=mode=="trial", first=mode=="first", candidate=mode=="candidate").get("/" + resource)
        else:
            if path == "/version.json":
                return self.metadata({"updated": summary(current() / "steps.json").get("updated")})
            file = FILES.get(path)
            if file is None and not path.startswith(("/sculpt/", "/references/")) and (current() / "steps.json").is_file():
                file = routes(current()).get(path)
        compressed = False
        if file is not None and file.suffix == ".bin" and not file.is_file():
            from mesh_store import actual, stored_size, reader
            if actual(file).is_file():
                try:
                    size = stored_size(file)
                except ValueError:
                    return self.send_error(409)
                compressed = True
        if file is None or not (compressed or file.is_file()):
            return self.send_error(404)
        self.send_response(200)
        self.send_header(
            "Content-Type", mimetypes.guess_type(file)[0] or "application/octet-stream"
        )
        self.send_header("Content-Length", str(size if compressed else file.stat().st_size))
        self.send_header("Cache-Control", "private, no-store")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.end_headers()
        try:
            if compressed:
                with reader(file) as data:
                    shutil.copyfileobj(data, self.wfile, 1024 * 1024)
            else:
                with file.open("rb") as data:
                    shutil.copyfileobj(data, self.wfile, 1024 * 1024)
        except (BrokenPipeError, ConnectionResetError):
            pass


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=5204)
    ReviewServer(("127.0.0.1", parser.parse_args().port), Request).serve_forever()
