"""Motion-array replay must be exact or refuse the archive."""

import hashlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile
import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE / "proof" / k) for k in ("106-articulation", "100-cast")]
import compact106 as compact
from cache100 import digest, write


class CompactTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        root = Path(scratch.name)
        mock = patch.object(compact, "OUT", root)
        mock.start()
        self.addCleanup(mock.stop)
        self.path = path = root / "take"
        path.mkdir()
        self.data = np.zeros((compact.CHUNK * 2 + 3, 17, 3))
        self.data[0, 2] = [1, -0.0, 3.75]
        self.data[compact.CHUNK, :, :] = np.arange(51).reshape(17, 3)
        self.data[-1, 0, 1] = np.nextafter(1.0, 2.0)
        np.savez(path / "mesh.npz", neutral=self.data[0])
        self.file = path / "samples.npy"
        np.save(self.file, self.data)
        self.sha = digest(self.file)
        self.archive = self.file.with_suffix(".npy.xor.zip")
        write(
            path / "samples.json",
            dict(
                mesh=digest(path / "mesh.npz"),
                samples=self.sha,
                frames=list(range(len(self.data))),
            ),
        )

    def test_roundtrip(self):
        compact.run(["take"], "compact")
        self.assertFalse(self.file.exists())
        y = compact.motion(self.file, self.sha)
        self.assertFalse(y.flags.writeable)
        self.assertEqual(y.tobytes(), self.data.tobytes())
        with self.assertRaisesRegex(ValueError, "receipt"):
            compact.motion(self.file, "0" * 64)
        compact.run(["take"], "restore")
        self.assertEqual(digest(self.file), self.sha)
        self.assertEqual(
            compact.motion(self.file, self.sha).tobytes(), self.data.tobytes()
        )

    def test_two_readers(self):
        path = self.path.parent / "decode"
        path.mkdir()
        (path / "portrait.glb").write_bytes(b"fixture")
        write(
            path / "export.json",
            dict(
                take=digest(self.path / "samples.json"),
                source="take",
                count=self.data.shape[1],
                clip=digest(path / "portrait.glb"),
            ),
        )
        refs = {}
        for i, k in enumerate(("three", "blender")):
            file = path / (k + ".raw")
            v = self.data.astype("f")
            v[5, 0, 0] = i + 1
            v.tofile(file)
            refs[file] = v
            write(
                path / (k + ".json"),
                dict(
                    reader=k,
                    manifest=digest(path / "export.json"),
                    samples=digest(file),
                ),
            )
        compact.run(["decode"], "compact")
        for file, v in refs.items():
            raw = v.tobytes()
            expected = hashlib.sha256(raw).hexdigest()
            self.assertEqual(compact.motion(file, expected).tobytes(), raw)
        compact.run(["decode"], "restore")
        for file, v in refs.items():
            self.assertEqual(file.read_bytes(), v.tobytes())

    def test_changed_block_leaves_plain_array_intact(self):
        with ZipFile(self.archive, "x") as z:
            z.writestr("prefix", b"header")
            z.writestr("0", b"short")
        with self.assertRaisesRegex(ValueError, "motion block"):
            compact.run(["take"], "compact")
        self.assertEqual(digest(self.file), self.sha)

    def test_otherwise_valid_archive_from_wrong_samples(self):
        other = self.path / "other.npy"
        np.save(other, self.data + 1)
        compact.store(other, self.archive, len(self.data), self.data[0].size, 8)
        with self.assertRaisesRegex(ValueError, "Replayed hash"):
            compact.run(["take"], "compact")
        self.assertEqual(digest(self.file), self.sha)

    def test_changed_plain_or_source(self):
        compact.run(["take"], "pack")
        self.file.write_bytes(b"stale")
        with self.assertRaisesRegex(ValueError, "motion data"):
            compact.run(["take"], "compact")
        (self.path / "mesh.npz").write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError, "Changed capture"):
            compact.run(["take"], "verify")
