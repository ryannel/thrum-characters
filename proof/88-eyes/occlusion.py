"""Measure exposed globe area through a blink on the actual exported triangles."""

import sys, json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pipeline"))
from raster import raster
from exported import parse
from take import face
from take_eyes import gaze


def audit(path):
    parts = dict(parse(path, parts=("Body", "Globe0", "Globe1")))
    eye = parts["Globe1"][0] * 1000
    center = eye.mean(0)
    center[0] = 0
    out = []
    for yaw, pitch in [(0, 0), (-32, 13), (37, -10)]:
        r = Rotation.from_euler("yx", [yaw, pitch], degrees=True).as_matrix()
        views = []
        for t in (6.12, 6.26, 6.31, 6.36, 6.50):
            w = face(t) | gaze(t)
            frames = []
            for key in ("Body", "Globe0", "Globe1"):
                v, f, shapes = parts[key]
                pos = v + sum(w[k] * a for k, a in shapes.items())
                q = (pos * 1000 - center) @ r.T
                _, _, z = raster(q * [8, -8, 1] + [512, 200, 0], f, 1024, 400)
                frames.append(z)
            views.append(
                [
                    round(float(np.count_nonzero(z > frames[0]) / 64), 3)
                    for z in frames[1:]
                ]
            )
        out.append(views)
    return out


if __name__ == "__main__":
    for name in sys.argv[1:]:
        data = {}
        for folder in ("take84", "eyes88"):
            path = ROOT / ".cache" / folder / name / "take.glb"
            result = audit(path)
            print(
                name,
                folder,
                "blink",
                [s[2] for s in result],
                "open",
                result[0][0],
                flush=True,
            )
            data[folder] = result
        (path.parent / "occlusion.json").write_text(json.dumps(data, indent=2))
