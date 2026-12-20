import hashlib
from pathlib import Path
import tempfile
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "proof/80-surface"))
import mesh_store


class PayloadTests(unittest.TestCase):
    def test_lossless_storage_and_legacy_access(self):
        data = bytes(range(251)) * 543
        key = hashlib.sha256(data).hexdigest()[:16]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / (key + ".bin")
            result = mesh_store.write_payload(path, data)
            self.assertEqual(result.suffix, ".zst")
            self.assertEqual(mesh_store.payload(path), data)
            self.assertEqual(mesh_store.write_payload(path, data), result)
            with mesh_store.reader(path) as src:
                self.assertEqual(
                    hashlib.file_digest(src, "sha256").hexdigest()[:16], key
                )
            with self.assertRaises(ValueError):
                mesh_store.write_payload(path, data + b"extra")
            path.write_bytes(data)
            self.assertEqual(mesh_store.actual(path), path)
            self.assertEqual(mesh_store.payload(path), data)
            self.assertEqual(mesh_store.write_payload(path, data), path)

    def test_key_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "0000000000000000.bin"
            with self.assertRaises(ValueError):
                mesh_store.write_payload(path, b"payload")
            self.assertFalse(list(Path(temp).iterdir()))

    def test_lossless_archive_and_legacy_priority(self):
        import numpy as np

        for n, m in [(71, 21), (5, 0)]:
            data = np.random.default_rng(16).bytes(15 * n + 12 * m)
            key = hashlib.sha256(data).hexdigest()[:16]
            with tempfile.TemporaryDirectory() as temp:
                path = Path(temp) / (key + ".bin")
                plain = mesh_store.write_payload(path, data)
                with self.assertRaises(ValueError):
                    mesh_store.archive(path, n + 1, m)
                dest = mesh_store.archive(path, n, m)
                self.assertEqual(mesh_store.actual(path), plain)
                self.assertEqual(mesh_store.stored_size(path), len(data))
                plain.unlink()
                self.assertEqual(mesh_store.actual(path), dest)
                self.assertEqual(mesh_store.stored_size(path), len(data))
                self.assertEqual(mesh_store.payload(path), data)
                self.assertEqual(mesh_store.write_payload(path, data), dest)
                with mesh_store.reader(path) as src:
                    self.assertEqual(src.read(), data)
                packed = bytearray(dest.read_bytes())
                packed[31] ^= 127
                dest.write_bytes(packed)
                with self.assertRaises(ValueError):
                    mesh_store.payload(path)
                dest.write_bytes(b"bad")
                with self.assertRaises(ValueError):
                    mesh_store.stored_size(path)
