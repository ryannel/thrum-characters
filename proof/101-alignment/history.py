"""Publish immutable comparisons to a read-only, loopback-only inspection desk."""

from collections import Counter
import argparse
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from urllib.parse import urlsplit
import mimetypes
from inspection.records import token, checksum, stream, compare, signature, SCHEMA

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[1] / ".cache/review101"
INDEX = CACHE / "comparisons"
UI = {"/": "desk.html", "/desk.css": "desk.css", "/desk.mjs": "desk.mjs"}


def open_run(key):
    folder = CACHE / token(key)
    if folder.is_symlink():
        raise ValueError("Check run folder")
    report = folder / "report.json"
    if report.is_symlink():
        raise ValueError("Check report")
    data = json.loads(report.read_bytes())
    if data["schema"] != SCHEMA or not data["rows"] or not data["cases"]:
        raise ValueError("Empty or unsupported study")
    plates = {}
    for case in data["cases"].values():
        for label in ("plate", "overlay", "detail", "clip"):
            if label not in case:
                continue
            image = folder / token(case[label])
            if image.suffix not in (".jpg", ".png", ".mp4") or image.is_symlink():
                raise ValueError("Unsupported evidence")
            plates[image.name] = checksum(image)
    return data, dict(label=key, assets=plates, report=checksum(report))


def register(label, after, before=None, gate=False):
    data, new = open_run(after)
    if before:
        base, old = open_run(before)
        comparison = compare(base, data)
        states = Counter(x["change"] for x in comparison["rows"].values())
    else:
        comparison = None
        old = None
        states = Counter(x["status"] for x in data["rows"].values())
    item = dict(
        key=token(label),
        after=new,
        before=old,
        changes=comparison,
        actor=data["actor"],
        stage=data["stage"],
        kind=data["kind"],
        split=data["split"],
    )
    INDEX.mkdir(exist_ok=True, parents=True)
    file = INDEX / (label + ".json")
    payload = stream(item)
    if file.exists():
        if file.read_bytes() != payload:
            raise FileExistsError("Keep previous comparison")
    else:
        with file.open("xb") as h:
            h.write(payload)
    print(label, data["actor"], data["kind"], dict(states), flush=True)
    if gate:
        if not before:
            raise ValueError("Regression gate needs a baseline")
        if comparison["regression"]:
            raise SystemExit(2)


def catalog():
    found = []
    for f in sorted(INDEX.glob("*.json")):
        if f.is_symlink():
            continue
        item = json.loads(f.read_bytes())
        if item["key"] != f.stem:
            raise ValueError("Check comparison key")
        found.append(item)
    return found


def resolve(path):
    if path in UI:
        return (HERE / UI[path]).read_bytes(), mimetypes.guess_type(UI[path])[
            0
        ] or "text/javascript"
    rows = catalog()
    if path == "/list":
        return (
            stream(
                [
                    {k: i[k] for k in ("key", "actor", "stage", "kind", "split")}
                    for i in rows
                ]
            ),
            "application/json",
        )
    for row in rows:
        if path == "/pair/" + row["key"]:
            return stream(row), "application/json"
        for run in (row["after"], row["before"]):
            if run is None:
                continue
            root = "/run/" + token(run["label"]) + "/"
            if not path.startswith(root):
                continue
            name = path[len(root) :]
            pinned = run["report"] if name == "report.json" else run["assets"].get(name)
            if pinned is None:
                continue
            f = CACHE / run["label"] / token(name)
            if f.parent.is_symlink() or f.is_symlink() or checksum(f) != pinned:
                raise ValueError("Changed evidence")
            return f.read_bytes(), mimetypes.guess_type(name)[0]
    return None


def byte_range(header, size):
    """Single HTTP range used by browser video players. Inclusive ends."""
    import re

    if not header:
        return None
    match = re.fullmatch(r"bytes=([0-9]{0,16})-([0-9]{0,16})", header.strip())
    if not match or size <= 0:
        raise ValueError("Invalid byte range")
    a, b = match.groups()
    if not a:
        if not b or int(b) == 0:
            raise ValueError("Empty suffix")
        return max(0, size - int(b)), size - 1
    lo, hi = int(a), min(size - 1, int(b)) if b else size - 1
    if lo > hi:
        raise ValueError("Unsatisfiable range")
    return lo, hi


class ReadOnly(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.headers.get("Host") not in {
            f"127.0.0.1:{self.server.server_port}",
            f"localhost:{self.server.server_port}",
        }:
            self.send_error(403)
            return
        try:
            resource = resolve(urlsplit(self.path).path)
        except (OSError, ValueError, KeyError):
            self.send_error(409, "Verify comparison receipts")
            return
        if not resource:
            self.send_error(404)
            return
        data, mime = resource
        offset = None
        if mime == "video/mp4":
            try:
                offset = byte_range(self.headers.get("Range"), len(data))
            except ValueError:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{len(data)}")
                self.end_headers()
                return
        self.send_response(206 if offset else 200)
        if mime == "video/mp4":
            self.send_header("Accept-Ranges", "bytes")
        if offset:
            lo, hi = offset
            self.send_header("Content-Range", f"bytes {lo}-{hi}/{len(data)}")
            data = data[lo : hi + 1]
        for k, v in [
            ("Content-Type", mime),
            ("Content-Length", str(len(data))),
            ("Cache-Control", "no-store"),
            ("X-Content-Type-Options", "nosniff"),
            ("Referrer-Policy", "no-referrer"),
            ("Cross-Origin-Resource-Policy", "same-origin"),
            (
                "Content-Security-Policy",
                "default-src 'self'; frame-ancestors 'none'; base-uri 'none'",
            ),
        ]:
            self.send_header(k, v)
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            # A seek or history change can abort a previous request.
            return

    def log_message(self, *args):
        pass


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="cmd", required=True)
    desk = sub.add_parser("serve")
    desk.add_argument("--port", default=5301, type=int)
    add = sub.add_parser("publish")
    add.add_argument("label")
    add.add_argument("after")
    add.add_argument("--before")
    add.add_argument("--gate", action="store_true")
    args = vars(cli.parse_args())
    if args.pop("cmd") == "publish":
        register(**args)
    else:
        with ThreadingHTTPServer(("127.0.0.1", args["port"]), ReadOnly) as server:
            print(f"http://127.0.0.1:{server.server_port}/", flush=True)
            server.serve_forever()


if __name__ == "__main__":
    main()
