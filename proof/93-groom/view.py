"""Private loopback viewer for checked-in scripts and local groom comparisons."""

from pathlib import Path
import sys
from http.server import ThreadingHTTPServer
import importlib.util

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "proof/92-speech"))
spec = importlib.util.spec_from_file_location(
    "speech_view", ROOT / "proof/92-speech/view.py"
)
prev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prev)
FILES, Review = prev.FILES, prev.Review
for name in "mara ivar orla arun ren sanaa lev".split():
    for key, sub in [
        ("groom", ""),
        ("swap", "swap"),
        ("v1", "v1"),
        ("v2", "v2"),
        ("edited", "edited"),
    ]:
        FILES[f"/{name}/{key}.glb"] = (
            ROOT / ".cache/groom93" / name / sub / "roundtrip.glb"
        )
if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", 5293), Review).serve_forever()
