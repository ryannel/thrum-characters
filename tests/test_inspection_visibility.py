"""Visible material is a first-class regression test, including missing images."""

from pathlib import Path
import numpy as np
import unittest
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "pipeline")]
from inspection.visibility import infer, measure, add, dice
from inspection.records import Record, compare
from inspection.sam import verify, stamp
import tempfile


class Visibility(unittest.TestCase):
    def setUp(self):
        y, x = np.mgrid[:80, :100]
        self.mask = (y >= 20) & (y < 50) & (x > 16) & (x < 70)
        self.p = np.stack([np.eye(3, dtype="f")[self.mask.astype(int)]] * 2)
        self.e = infer(self.p, (1,), self.mask.shape)

    def test_exact(self):
        data = measure(self.e, self.mask, 0.2)
        self.assertEqual(data["status"], "close")
        self.assertEqual(data["error"], 0.0)
        self.assertEqual(data["details"]["p95_edge_mm"], 0.0)
        self.assertAlmostEqual(data["details"]["observed"], 63.6)

    def test_shift_and_erosion(self):
        m = np.roll(self.mask, 10, axis=1)
        d = measure(self.e, m, 0.2)
        self.assertAlmostEqual(d["details"]["dx"], 2.0)
        self.assertEqual(d["details"]["area_delta"], 0.0)
        self.assertGreater(d["details"]["missing_mm2"], 0.0)
        self.assertGreater(d["details"]["extra_mm2"], 0.0)
        self.assertNotEqual(d["status"], "close")
        self.assertEqual(
            measure(self.e, self.mask & np.roll(self.mask, 27, 1), 0.2)["status"],
            "deficit",
        )

    def test_area_shrink_and_lost_view(self):
        result = measure(self.e, self.mask & False, 0.2)
        self.assertEqual(result["status"], "missing")
        self.assertEqual(result["error"], 1.0)
        self.assertEqual(
            measure(self.e, self.mask.copy(), 0.2, visible=0.12)["status"], "weak"
        )
        none = infer(self.p, (2,), self.mask.shape)
        self.assertEqual(measure(none, self.mask, 0.2)["status"], "excess")
        self.assertEqual(
            measure(none, self.mask & False, 0.2)["status"], "insufficient"
        )

    def test_no_agreement(self):
        self.p[0] = self.p[0, :, :, ::-1]
        self.p[0, :, :] = [1.0, 0.0, 0.0]
        e = infer(self.p, (1,), self.mask.shape)
        self.assertEqual(e.split_dice, 0.0)
        self.assertEqual(measure(e, self.mask, 0.2)["status"], "weak")
        with self.assertRaises(ValueError):
            infer(self.p * 0.4, (1,), self.mask.shape)

    def test_records(self):
        def run(visible, target):
            book = Record("pilot", "surface", "bytes", "fit", "mouth", "v1")
            case = book.case("smile", "angle", dict(source="example"))
            add(book, case, "tongue", measure(self.e, target, 0.2, visible=visible))
            return book.result()

        target = run(1.0, self.mask)
        r = compare(target, run(1.0, self.mask & False))
        key = "smile/angle/tongue/overlap"
        self.assertEqual(r["rows"][key]["change"], "regressed")
        bad = run(0.01, self.mask)
        self.assertEqual(compare(target, bad)["rows"][key]["change"], "lost")
        self.assertFalse(compare(bad, run(0.01, self.mask & False))["regression"])
        self.assertEqual(compare(bad, target)["rows"][key]["change"], "new")

    def test_pins(self):
        with tempfile.TemporaryDirectory() as t:
            with self.assertRaises(ValueError):
                verify(Path(t))
        with self.assertRaises(ValueError):
            stamp(self.mask)
        a = np.zeros((4, 5, 3), dtype=np.uint8)
        self.assertNotEqual(stamp(a), stamp(a.reshape(5, 4, 3)))
