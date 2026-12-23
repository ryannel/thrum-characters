"""Private reloaded comparisons. Only allowlisted loopback assets."""

from pathlib import Path
import sys
from http.server import ThreadingHTTPServer
import importlib.util

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "proof/93-groom"))
spec = importlib.util.spec_from_file_location(
    "groom_view", ROOT / "proof/93-groom/view.py"
)
prev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prev)
FILES, Review = prev.FILES, prev.Review
for name in "mara ivar orla arun ren sanaa lev".split():
    for key, sub in [("sculpt", ""), ("combined", "combined")]:
        FILES[f"/{name}/{key}.glb"] = (
            ROOT / ".cache/diff94" / name / sub / "roundtrip.glb"
        )
if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", 5294), Review).serve_forever()
