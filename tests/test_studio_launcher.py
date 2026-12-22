"""Private workspace filenames, authentication boundary and session reuse."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch


class StudioLauncher(unittest.TestCase):
    def setUp(self):
        scope = runpy.run_path(str(Path(__file__).resolve().parents[1] / "notebook"))
        self.launch = scope["main"]
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        home = self.home = Path(temp.name).resolve()
        work = self.work = home / "work"
        work.mkdir()
        (home / "runtime").mkdir()
        self.env = self.launch.__globals__
        self.env.update(HOME=home, WORK=work, initialize=lambda: {},
                        fresh_copy=lambda path, env: path.write_text("fresh template"))
        self.studio = work / "Orla Studio.ipynb"
        self.path = "/lab/tree/Orla%20Studio.ipynb"

    def record(self, **changes):
        info = dict(pid=421, port=8894, root_dir=str(self.work), url="http://127.0.0.1:8894/",
                    token="never-echo-this")
        (self.home / "runtime/jpserver-421.json").write_text(json.dumps({**info, **changes}))

    def test_normal_launch_matches_the_shared_link_and_keeps_old_copy(self):
        old = self.work / "Orla.ipynb"
        old.write_text("private")
        self.assertEqual(self.env["working_copy"]({}), self.studio)
        self.assertEqual(old.read_text(), "private")
        self.assertIn("--LabApp.default_url=" + self.path, self.env["server"](self.work, 8894))
        self.studio.write_text("mine")
        self.env["working_copy"]({})
        self.assertEqual(self.studio.read_text(), "mine")

    def test_second_launch_keeps_edits_even_on_template_upgrade(self):
        self.studio.write_text("edited")
        stamp = self.home / "studio-template.sha256"
        stamp.write_text("older")
        self.record()
        output = io.StringIO()
        with patch("os.kill") as check, patch("webbrowser.open") as browser, \
                patch("sys.argv", ["notebook", "orla"]), redirect_stdout(output):
            self.launch()
            check.assert_called_once_with(421, 0)
            browser.assert_called_once_with("http://127.0.0.1:8894" + self.path)
        self.assertNotIn("never-echo-this", output.getvalue())
        self.assertEqual(self.studio.read_text(), "edited")
        self.assertEqual(stamp.read_text(), "older")
        self.assertEqual(list(self.work.iterdir()), [self.studio])

    def test_no_browser_can_report_the_running_private_port(self):
        self.record(port=8934, url="http://127.0.0.1:8934/")
        output = io.StringIO()
        with patch("os.kill"), patch("webbrowser.open") as browser, \
                patch("sys.argv", ["notebook", "orla", "--no-browser"]), redirect_stdout(output):
            self.launch()
            browser.assert_not_called()
        self.assertIn("http://127.0.0.1:8934" + self.path, output.getvalue())
        self.assertNotIn("never-echo-this", output.getvalue())
        self.assertTrue(self.studio.exists())

    def test_session_must_match_process_and_private_root(self):
        with patch("os.kill") as check:
            for changes in (dict(pid=0), dict(pid=411), dict(root_dir=str(self.home)),
                            dict(url="http://127.0.0.1:8894/other/")):
                self.record(**changes)
                self.assertIsNone(self.env["running_port"]())
            check.assert_not_called()
            self.record()
            check.side_effect = ProcessLookupError
            self.assertIsNone(self.env["running_port"]())
            check.side_effect = PermissionError
            with self.assertRaisesRegex(SystemExit, "No notebooks were changed"):
                self.env["running_port"]()
