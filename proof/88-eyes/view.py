from pathlib import Path
import sys
from http.server import ThreadingHTTPServer

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "proof/84-take"))
from serve import FILES, Review

for person in "mara ivar orla arun ren sanaa lev".split():
    for key, folder, file in [
        ("eyes", "eyes88", "take"),
        ("packed", "eyes88", "roundtrip"),
        ("skin", "light87", "take"),
        ("hero", "light87", "roundtrip"),
    ]:
        FILES[f"/{person}/{key}.glb"] = (
            root / ".cache" / folder / person / (file + ".glb")
        )
ThreadingHTTPServer(("127.0.0.1", 5288), Review).serve_forever()
