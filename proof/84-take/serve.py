"""Loopback only. Expose a fixed list of review files."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import mimetypes, re, shutil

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
        size = path.stat().st_size
        # Chromium treats an unseekable localhost audio stream as live.
        # WAVs here are short, fixed-length, private companions.
        header = self.headers.get("Range") if path.suffix == ".wav" else None
        start, end = 0, size - 1
        if header:
            parts = re.fullmatch(r"bytes=([0-9]{0,16})-([0-9]{0,16})", header)
            if parts and parts[1]:
                start = int(parts[1])
                if parts[2]:
                    end = min(end, int(parts[2]))
            elif parts and parts[2]:
                start = max(0, size - int(parts[2]))
            else:
                start = size
            if start > end:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
        self.send_response(206 if header else 200)
        if path.suffix == ".wav":
            self.send_header("Accept-Ranges", "bytes")
        if header:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header(
            "Content-Type", mimetypes.guess_type(path)[0] or "application/octet-stream"
        )
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        with path.open("rb") as f:
            if header:
                f.seek(start)
                self.wfile.write(f.read(end - start + 1))
            else:
                shutil.copyfileobj(f, self.wfile)


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", 5284), Review).serve_forever()
