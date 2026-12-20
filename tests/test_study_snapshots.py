"""An inspection process may read a measurement while a new one is written."""

from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = spec_from_file_location("study_snapshot", ROOT / "proof/78-depth/common.py")
store = module_from_spec(spec)
spec.loader.exec_module(store)


class StudySnapshots(unittest.TestCase):
    def test_existing_reader_finishes_old_record(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "measure" / "card.json"
            store.save(path, {"stage": 1})
            before = path.read_bytes()
            with path.open("rb") as reader:
                store.save(path, {"stage": np.int32(2), "a": np.array([3, 5])})
                self.assertEqual(reader.read(), before)
            self.assertEqual(
                path.read_text(), json.dumps({"stage": 2, "a": [3, 5]}, indent=2) + "\n"
            )
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_failure_leaves_readable_record_and_no_intermediate(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "card.json"
            store.save(path, {"id": 1})
            with self.assertRaises(ValueError):
                store.save(path, {"score": np.nan})
            with patch.object(Path, "replace", side_effect=OSError("interruption")):
                with self.assertRaisesRegex(OSError, "interruption"):
                    store.save(path, {"id": 2})
            self.assertEqual(store.read(path), {"id": 1})
            self.assertEqual(list(path.parent.iterdir()), [path])
