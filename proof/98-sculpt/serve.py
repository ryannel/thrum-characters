"""Private, read-only review server. Only expose the active study outputs on loopback."""

import mimetypes
import argparse
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit
from target import SUBJECT, HOME, HERE, ROOT, ORBIT, read, digest, write

THREE = ROOT / "node_modules/three"
ASSETS = {
    "/": HERE / "review.html",
    "/review.css": HERE / "review.css",
    "/review.mjs": HERE / "review.mjs",
}
for file in ("three.module.js", "three.core.js"):
    ASSETS["/lib/" + file] = THREE / "build" / file
for file in (
    "controls/OrbitControls.js",
    "loaders/GLTFLoader.js",
    "utils/BufferGeometryUtils.js",
    "utils/SkeletonUtils.js",
):
    ASSETS["/addons/" + file] = THREE / "examples/jsm" / file
for key in (*ORBIT, "turnaround"):
    ASSETS[f"/target/{key}.png"] = HOME / "review" / (key + ".png")
STATE = HOME / "review" / "active.json"


def publish(label):
    if not re.fullmatch(r"[a-z0-9-]+", label):
        raise ValueError("Invalid output name")
    folder = HOME / label
    master = read(folder / "master.json")
    runtime = read(folder / "runtime.json")
    source = read(HOME / "lock.json")
    if (
        digest(folder / SUBJECT.glb) != runtime["sha256"]
        or digest(folder / SUBJECT.blend) != master["sha256"]
        or runtime["source"] != master["sha256"]
        or master["source"] != source["fingerprint"]
    ):
        raise ValueError("Mismatched files")
    camera = read(HOME / "parametric/shape.json")
    from bind import cameras

    sensors = {
        ob.name: dict(
            origin=ob.centre.tolist(), pitch=ob.pitch, shape=ob.size, height=ob.height
        )
        for ob in cameras()
    }
    write(
        STATE,
        dict(
            stem=SUBJECT.stem,
            sensors=sensors,
            label=label,
            glb=runtime["sha256"],
            frames=runtime["frames"],
            fps=runtime["fps"],
            bones=runtime["bones"],
            level=runtime["level"],
            keys=len(runtime["meshes"]["Master"]["morphs"]),
            views={k: r["cam"] for k, r in camera["metrics"].items()},
        ),
    )
    print("Selected", label, flush=True)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.headers.get("Host") not in {
            f"127.0.0.1:{self.server.server_port}",
            f"localhost:{self.server.server_port}",
        }:
            self.send_error(403)
            return
        path = urlsplit(self.path).path
        if path == "/active.json":
            src = STATE
        elif path == "/" + SUBJECT.glb:
            src = HOME / read(STATE)["label"] / SUBJECT.glb
        else:
            src = ASSETS.get(path)
        if not src or not src.is_file():
            self.send_error(404)
            return
        self.send_response(200)
        mime = {".mjs": "text/javascript", ".glb": "model/gltf-binary"}.get(
            src.suffix, mimetypes.guess_type(str(src))[0]
        )
        self.send_header("Content-Type", mime or "application/octet-stream")
        self.send_header("Content-Length", str(src.stat().st_size))
        self.send_header("Cache-Control", "private, no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.end_headers()
        try:
            with src.open("rb") as f:
                while data := f.read(262144):
                    self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--label")
    cli.add_argument("--port", type=int, default=5298)
    cli.add_argument("--select", action="store_true")
    args = cli.parse_args()
    if args.label:
        publish(args.label)
    if not args.select:
        print(f"http://127.0.0.1:{args.port}/", flush=True)
        ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
