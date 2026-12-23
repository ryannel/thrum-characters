"""Loopback only. Expose a fixed list of review files."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import mimetypes, shutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
THREE = ROOT / "node_modules/three"
FILES = {
    "/": HERE / "index.html",
    "/three.js": THREE / "build/three.module.js",
    "/three.core.js": THREE / "build/three.core.js",
}
for module in [
    "loaders/GLTFLoader.js",
    "utils/BufferGeometryUtils.js",
    "utils/SkeletonUtils.js",
    "controls/OrbitControls.js",
]:
    FILES["/" + module] = THREE / "examples/jsm" / module
for person in "ivar mara orla ren arun sanaa lev".split():
    for file in ("take.glb", "take.json", "front.png", "baseline.glb", "roundtrip.glb"):
        FILES[f"/{person}/{file}"] = ROOT / ".cache/take84" / person / file


class Review(BaseHTTPRequestHandler):
    def do_GET(self):
        path = FILES.get(self.path.split("?")[0])
        if not path or not path.is_file():
            return self.send_error(404)
        self.send_response(200)
        self.send_header(
            "Content-Type", mimetypes.guess_type(path)[0] or "application/octet-stream"
        )
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(path.stat().st_size))
        self.end_headers()
        with path.open("rb") as f:
            shutil.copyfileobj(f, self.wfile)


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", 5284), Review).serve_forever()
