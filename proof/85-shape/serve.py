"""Reuse the private study 84 review surface on a separate port."""

from pathlib import Path
import sys
from http.server import ThreadingHTTPServer

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "proof/84-take"))
from serve import FILES, Review

for person in "mara ivar orla arun ren sanaa lev".split():
    FILES[f"/{person}/layer.glb"] = root / ".cache/shape85" / person / "roundtrip.glb"
ThreadingHTTPServer(("127.0.0.1", 5285), Review).serve_forever()
