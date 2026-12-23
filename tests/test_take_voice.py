"""Motion controls and subdivision stencils independent of any captured subject."""

import sys, unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from base import T, obj, target
from conform import islands
from take_voice import events, controls, limit_margin, shape_bank


class Speech(unittest.TestCase):
    def test_timing(self):
        meta = dict(
            tokens="$mAbip$", frames=[8, 2, 4, 2, 6, 2, 5], frameSec=0.025, start=4.0
        )
        ts = np.arange(421) / 60
        curves = controls(meta, ts)
        for k, v in curves.items():
            self.assertTrue(np.all((v >= 0) & (v <= 1)), k)
        for k, at, _ in events(meta):
            if k not in "bmp":
                continue
            for i in [int(at * 60), int(at * 60) + 1]:
                self.assertAlmostEqual(curves["speechPress"][i], 1.0)
                self.assertEqual(curves["jawOpen"][i], 0.0)
        self.assertGreater(curves["jawOpen"].max(), 0.10)
        self.assertEqual(curves["speechPress"][-1], 0.0)
        with self.assertRaises(ValueError):
            events({**meta, "frames": [1]})
        with self.assertRaises(ValueError):
            events({**meta, "tokens": "$mAbipX"})

    def test_limit_seal(self):
        f = islands()[0]
        v = obj(T / "base.obj")[0][:13380] * 100
        smile = sum(
            target("faceunits/mouthSmile" + k + ".target")[: len(v)] * 100
            for k in ["Left", "Right"]
        )
        m, cut = limit_margin(f, len(v))
        np.testing.assert_allclose(m @ np.ones(len(v)), 1.0, atol=1e-8)
        shapes = shape_bank(v, smile, f, 100.0)
        self.assertTrue(all(np.isfinite(s).all() for s in shapes.values()))
        for press in [0.0, 1.0]:
            for grin in [0.0, 0.15, 0.30]:
                y = (
                    v
                    + shapes["sealBase"]
                    + press * shapes["speechPress"]
                    + grin * (smile + shapes["sealSmile"])
                    + press * grin / 0.30 * shapes["pressSmile"]
                )
                arc = m @ y

                def sample(path):
                    path = path[np.argsort(path[:, 0])]
                    return np.interp(np.linspace(-12, 12, 41), path[:, 0], path[:, 1])

                dy = sample(arc[:cut]) - sample(arc[cut:])
                self.assertLess(float(np.max(abs(dy))), 0.06)
                self.assertGreater(float(dy.min()), -0.01)
