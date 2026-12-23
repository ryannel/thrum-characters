from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pipeline"))
from take_build import build, DEV, TEST
import take_eyes

for name in sys.argv[1:]:
    if name not in DEV + TEST:
        raise ValueError(name)
    build(name, optics=take_eyes, destination=ROOT / ".cache/eyes88")
