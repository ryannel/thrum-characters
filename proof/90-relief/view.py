"""Private, read-only review of explicitly named artifacts on loopback."""

from pathlib import Path
import sys
from http.server import ThreadingHTTPServer

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "proof/84-take"))
from serve import FILES, Review

for name in "mara ivar orla arun ren sanaa lev".split():
    for key, folder in [
        ("packed", "eyes88"),
        ("hero", "light87"),
        ("relief", "relief90"),
    ]:
        FILES[f"/{name}/{key}.glb"] = root / ".cache" / folder / name / "roundtrip.glb"
if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", 5290), Review).serve_forever()
