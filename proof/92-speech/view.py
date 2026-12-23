"""Private, read-only motion and audio review on loopback."""

from scratch import ROOT, CACHE
import sys
from http.server import ThreadingHTTPServer

sys.path.insert(0, str(ROOT / "proof/90-relief"))
from importlib.util import module_from_spec, spec_from_file_location

spec = spec_from_file_location("relief_review", ROOT / "proof/90-relief/view.py")
previous = module_from_spec(spec)
spec.loader.exec_module(previous)
FILES, Review = previous.FILES, previous.Review

for n in "mara ivar orla arun ren sanaa lev".split():
    FILES[f"/{n}/speech.glb"] = CACHE / n / "roundtrip.glb"
    for line in ["Approach", "Reply", "Pickup"]:
        FILES[f"/{n}/{line}.wav"] = CACHE / n / (line + ".wav")
        FILES[f"/{n}/{line}.json"] = CACHE / n / (line + ".json")
if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", 5292), Review).serve_forever()
