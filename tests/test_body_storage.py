"""Preserve working geometry, timestamps and published bytes when sharing blocks."""
import hashlib
from pathlib import Path
import shutil
import stat
import tempfile
import unittest

from tests.body_imports import study_imports

with study_imports():
    import h3_mesh_storage as storage


class WorkFiles(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        data = b"surface evidence"
        self.path = Path(tmp.name)/"surface.glb"
        self.source = Path(tmp.name)/(hashlib.sha256(data).hexdigest()+".glb")
        for p in (self.path,self.source):
            p.write_bytes(data)
        self.path.chmod(0o640)
        self.source.chmod(0o600)

    def test_verify_then_replace_only_with_independent_bytes(self):
        before = self.path.stat()
        self.assertEqual(storage.verified(self.source,self.path),before.st_size)
        self.assertEqual(self.path.stat().st_ino,before.st_ino)
        storage.verified(self.source,self.path,shutil.copyfile)
        self.assertNotEqual(self.source.stat().st_ino,self.path.stat().st_ino)
        self.assertEqual(stat.S_IMODE(self.path.stat().st_mode),0o640)
        self.assertEqual(self.path.stat().st_mtime_ns,before.st_mtime_ns)
        self.assertEqual(self.path.read_bytes(),self.source.read_bytes())
        self.path.write_bytes(b"later")
        self.assertEqual(self.source.read_bytes(),b"surface evidence")

    def test_refuse_changed_or_linked_file(self):
        self.path.write_bytes(b"="*self.path.stat().st_size)
        with self.assertRaises(ValueError):
            storage.verified(self.source,self.path,shutil.copyfile)
        link = self.path.parent/"other.glb"
        link.symlink_to(self.source)
        self.assertEqual(storage.verified(self.source,link,shutil.copyfile),0)
        self.assertTrue(link.is_symlink())

    def test_interrupted_and_stale_copies_do_not_replace_work(self):
        with self.assertRaises(ValueError):
            storage.verified(self.source,self.path,lambda a,b:b.write_bytes(b"bad"))
        self.assertEqual(self.path.read_bytes(),self.source.read_bytes())
        def concurrent_update(a,b):
            shutil.copyfile(a,b)
            self.path.write_bytes(b"replacement")
        with self.assertRaises(ValueError):
            storage.verified(self.source,self.path,concurrent_update)
        self.assertEqual(self.path.read_bytes(),b"replacement")
