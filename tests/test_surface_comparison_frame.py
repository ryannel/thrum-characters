"""An updated fitter may reuse measurements only for identical observations."""

from pathlib import Path
import tempfile
import json
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "proof/80-surface"))
from trial_audit import in_comparison_frame


class MatchedTrial(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.old = dict(
            cameras={"sensor": {"z": 0}},
            range={"sensor": {"gain": 1}},
            sheet="a",
            calibration="first",
        )
        self.new = {**self.old, "calibration": "other"}
        self.write(self.old)
        self.write(self.new)

    def write(self, card, *, camera=0, source=None, override=None):
        data = dict(
            source={
                "code": card["calibration"],
                "sheet": card["sheet"],
                "packs": ["a"],
                "fit": {"start": 0},
                **(source or {}),
            },
            range=card["range"],
            cameras={"sensor": {"z": camera}},
            overrides=override,
        )
        (self.root / (card["calibration"] + "-calibration.json")).write_text(
            json.dumps(data)
        )

    def test_exact_replay_leaves_archives_unchanged(self):
        files = {p: p.read_bytes() for p in self.root.iterdir()}
        copy = in_comparison_frame(self.root, self.old, self.new)
        self.assertEqual(copy["calibration"], "first")
        self.assertEqual(copy["generationCalibration"], "other")
        self.assertEqual(self.new["calibration"], "other")
        self.assertEqual(files, {p: p.read_bytes() for p in self.root.iterdir()})

    def test_mismatch_refused_even_for_one_sensor_or_same_label_on_the_sheet(self):
        for kwargs in (
            dict(source={"packs": ["b"]}),
            dict(source={"fit": {"start": 1}}),
            dict(override={"sensor": {"shift": 1}}),
            dict(camera=1.0e-12),
        ):
            self.write(self.new, **kwargs)
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                in_comparison_frame(self.root, self.old, self.new)

    def test_different_depth_gain_refused(self):
        self.new["range"] = {"sensor": {"gain": 1.001}}
        self.write(self.new)
        with self.assertRaises(ValueError):
            in_comparison_frame(self.root, self.old, self.new)
