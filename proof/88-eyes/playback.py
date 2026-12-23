"""Visible eye area in the head frame, including skinning, morphs and interpolation."""

import sys, json, subprocess, time
import numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pipeline"))
from raster import raster

TIMES = [0.63, 2.65, 4.01, 6.31, 6.13, 6.26, 6.35, 6.52]
ANGLES = [(0, 0), (-32, 13), (37, -10)]


def replay(path):
    stream = subprocess.check_output(
        [
            "node",
            str(Path(__file__).with_name("sample.mjs")),
            str(path),
            *map(str, TIMES),
        ]
    )
    offset = 0

    def read(n, dtype="i"):
        nonlocal offset
        a = np.frombuffer(stream, dtype=dtype, offset=offset, count=n)
        offset += n * 4
        return a

    parts = []
    for _ in range(3):
        n, k = read(2)
        parts.append((n, read(k).reshape(-1, 3)))
    results = []
    for t in TIMES:
        frames = [(read(n * 3, "f").reshape(-1, 3), tri) for n, tri in parts]
        center = np.mean([(v.min(0) + v.max(0)) / 2 for v, _ in frames[1:]], axis=0)
        views = []
        for yaw, pitch in ANGLES:
            r = Rotation.from_euler("yx", [yaw, pitch], degrees=True).as_matrix()
            depth = []
            for v, f in frames:
                q = (v - center) @ r.T
                a, b, c = q[f].transpose(1, 0, 2)
                front = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) > (
                    b[:, 1] - a[:, 1]
                ) * (c[:, 0] - a[:, 0])
                _, _, z = raster(q * [8, -8, 1] + [512, 240, 0], f[front], 1024, 480)
                depth.append(z)
            views.append(
                [
                    round(float(np.count_nonzero(z > depth[0]) / 64), 3)
                    for z in depth[1:]
                ]
            )
        results.append(views)
    if offset != len(stream):
        raise ValueError("Unexpected vertex data")
    return results


if __name__ == "__main__":
    folder = sys.argv[1]
    for n in sys.argv[2:]:
        start = time.monotonic()
        out = ROOT / ".cache" / folder / n
        dest = out / "playback.json"
        files = {
            "control": ROOT / ".cache/take84" / n / "take.glb",
            "direct": out / "take.glb",
            "reopened": out / "roundtrip.glb",
        }
        data = dict(times=TIMES, angles=ANGLES)
        for label, path in files.items():
            samples = replay(path)
            data[label] = samples
            print(
                n,
                label,
                "max blink area",
                np.max(samples[:4]),
                "frontal open",
                samples[4][0],
                flush=True,
            )
        data["seconds"] = round(time.monotonic() - start, 2)
        dest.write_text(json.dumps(data, indent=2))
