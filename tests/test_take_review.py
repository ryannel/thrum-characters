"""Exercise scrubbable local WAVs with no listening socket or private files."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import tempfile
import io
import unittest

spec = spec_from_file_location(
    "take_viewer", Path(__file__).resolve().parents[1] / "proof/84-take/serve.py"
)
viewer = module_from_spec(spec)
spec.loader.exec_module(viewer)


class ReviewAudio(unittest.TestCase):
    def request(self, value=None, suffix="wav"):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / ("sample." + suffix)
            p.write_bytes(b"0123456789")
            key = "/audio-test"
            viewer.FILES[key] = p
            try:
                h = viewer.Review.__new__(viewer.Review)
                h.headers = {"Range": value} if value is not None else {}
                h.path = key + "?t=1"
                h.wfile = io.BytesIO()
                h.request_version = "HTTP/1.1"
                h.send_response = lambda status: setattr(h, "status", status)
                h.do_GET()
                headers, payload = h.wfile.getvalue().split(b"\r\n\r\n", 1)
                return (
                    h.status,
                    dict(line.split(": ", 1) for line in headers.decode().splitlines()),
                    payload,
                )
            finally:
                del viewer.FILES[key]

    def test_seek(self):
        for req, result, span in [
            ("bytes=4-7", b"4567", "4-7"),
            ("bytes=7-", b"789", "7-9"),
            ("bytes=9-20", b"9", "9-9"),
            ("bytes=-3", b"789", "7-9"),
        ]:
            with self.subTest(req=req):
                status, h, payload = self.request(req)
                self.assertEqual((status, payload), (206, result))
                self.assertEqual(h["Content-Length"], str(len(result)))
                self.assertEqual(h["Content-Range"], f"bytes {span}/10")
                self.assertEqual(h["Accept-Ranges"], "bytes")

    def test_invalid_or_multiple(self):
        for req in ["bytes=10-11", "bytes=6-5", "bytes=1-3,5-9", "bytes=-0", "bytes=-"]:
            self.assertEqual(
                self.request(req), (416, {"Content-Range": "bytes */10"}, b"")
            )

    def test_ordinary_file(self):
        for request, suffix in [(None, "wav"), ("bytes=2-3", "glb")]:
            status, headers, payload = self.request(request, suffix)
            self.assertEqual((status, payload), (200, b"0123456789"))
            self.assertEqual(headers["Cache-Control"], "no-store")
