"""Private viewer progress must track atomic installs, without transmitting the pixel audit on each poll."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

SOURCE = Path(__file__).resolve().parents[1] / "proof/80-surface/serve.py"
spec = importlib.util.spec_from_file_location("private_surface_preview", SOURCE)
viewer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(viewer)


class HeaderTest(unittest.TestCase):
    def test_release_changes_visible_summary_and_preserves_audits(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            data = {"sheet": "a", "steps": [], "updated": "one"}
            path = directory / "steps.json"
            for index in (1, 2):
                stage = dict(key=str(index) * 16, stage=index, sheet="a", frontFixed=12,
                             inspections={"a": [1, 2, 3]}, cameras={"b": 5})
                data["steps"].append(stage)
                pending = directory / "next.json"
                pending.write_text(json.dumps(data))
                pending.replace(path)
                row = viewer.summary_fields(directory, "a")
                self.assertEqual(row["stage"], index)
                self.assertEqual(row["ready"], index == 2)
                self.assertEqual(json.loads(path.read_text()), data)
                self.assertNotIn("inspections", viewer.summary(path)["steps"][0])
                self.assertIn("/" + stage["key"] + ".bin", viewer.routes(directory))
            with self.assertRaises(ValueError):
                viewer.summary_fields(directory, "another")


class TurnReviewTest(unittest.TestCase):
    def test_only_the_measured_mesh_receives_its_inspection_rectangles(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            key = "a" * 16
            card = dict(key=key, sheet="capture", solverKey="first", stage=10,
                        neutralGlb={"sha256": "measured"},
                        inspections={"left": {"focus": {}, "view": "left"}})
            data = dict(updated="2000", steps=[card], sheet="capture")
            path = directory / "work-steps.json"
            path.write_text(json.dumps(data))
            rect = dict(box=[1, 2, 3, 4], events=5)
            hint = dict(export=key, solver="first", sheet="capture", glb="measured",
                        turnStepMm=1.5, views={"left": {"ridges": [rect], "flattened": []}})
            spot = directory / (key + ".turns.json")
            for altered in ("solver", "export", "sheet", "glb", None):
                packet = {**hint, altered: "wrong"} if altered else hint
                spot.write_text(json.dumps(packet))
                summary = viewer.history(path)
                self.assertNotIn("inspections", summary["steps"][0])
                full = viewer.history(path, full=True)
                self.assertEqual(full["updated"], summary["updated"])
                focus = full["steps"][0]["inspections"]["left"]["focus"]
                self.assertEqual(focus.get("ridges"), None if altered else [rect])
            self.assertEqual(json.loads(path.read_text()), data)


class RefinementTest(unittest.TestCase):
    def test_only_a_refinement_of_the_current_ten_view_fit_is_shown(self):
        names = [str(x) for x in range(10)]
        parent = dict(key="a"*16, sheet="capture", solverKey="first", stage=10,
                      used=names, cameras={"0": 7}, range={"0": 3})
        new = dict(parent, key="b"*16, solverKey="second", parentKey=parent["key"],
                   parentSolver=parent["solverKey"], refined=True,
                   neutralGlb={"viewerMesh": "b"*16},
                   changes={n: dict(previous="a"*16, current="b"*16, image="1"*16 + ".delta.png") for n in names})
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            series = directory / "work-steps.json"
            ptr = directory / "refined.json"
            series.write_text(json.dumps(dict(sheet="capture", steps=[parent], updated="one")))
            for changed in [{}, dict(cameras={"0": 8}), dict(range={"0": 4}),
                            dict(sheet="old"), dict(used=names[:-1]), dict(changes={}),
                            dict(parentSolver="older"), dict(parentKey="other")]:
                ptr.write_text(json.dumps(dict(sheet="capture", steps=[dict(new, **changed)], updated="two")))
                for full in [False, True]:
                    found = viewer.history(series, full=full)
                    self.assertEqual(len(found["steps"]), 1 if changed else 2)
                    self.assertEqual(found["updated"], "one" if changed else "two")
                    self.assertEqual(found["steps"][-1]["used"], names)
                    self.assertEqual(found["steps"][-1]["stage"], 10 if changed else 11)
                routes = viewer.routes(directory, work=True)
                self.assertEqual("/" + new["key"] + ".bin" in routes, not changed)
                self.assertEqual("/" + "1"*16 + ".delta.png" in routes, not changed)
            self.assertEqual(json.loads(series.read_text())["steps"], [parent])


class FirstFitTest(unittest.TestCase):
    def test_pinned_history_never_follows_the_latest_mesh_or_measurements(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            for i, prefix in enumerate(("first", "work", "trial", "candidate"), start=1):
                key = str(i) * 16
                row = dict(key=key, stage=10, sheet="same", inspections={"below": {"n": i}},
                           cameras={"below": i}, changes={"below": {"image": key+".delta.png"}})
                path = directory / (prefix + "-steps.json")
                path.write_text(json.dumps(dict(sheet="same", steps=[row], updated="one")))
            pin = directory / "first-steps.json"
            full = viewer.history(pin, full=True)
            self.assertEqual(full["steps"][0]["cameras"]["below"], 1)
            self.assertEqual(full["steps"][0]["inspections"]["below"]["n"], 1)
            routes = viewer.routes(directory, work=True, first=True)
            self.assertEqual(routes["/steps.json"], pin)
            next_fit = viewer.routes(directory, work=True, candidate=True)
            self.assertEqual(next_fit["/steps.json"], directory / "candidate-steps.json")
            for i in (1,2,3,4):
                for ext in (".delta.png", ".bin", ".ao"):
                    self.assertEqual("/"+str(i)*16+ext in routes, i==1)
                    self.assertEqual("/"+str(i)*16+ext in next_fit, i==4)


class PreviewTests(unittest.TestCase):
    def test_trial_needs_a_full_matched_audit_and_its_live_comparator(self):
        names = [str(x) for x in range(10)]
        before = dict(key='a'*16, cameras={'0':'axis'}, used=names, sheet='capture',
                      range={'0':1}, calibration='first', previous=True)
        after = dict(before, key='b'*16, previous=False, trial='tag', neutralGlb={'viewerMesh':'b'*16})
        match = dict(before=before['key'],after=after['key'],checked=names)
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            (root/'work-steps.json').write_text(json.dumps(dict(sheet='capture',updated='stamp',steps=[before])))
            def trial(a=after,checked=match):
                viewer._summary.cache_clear()
                (root/'trial-steps.json').write_text(json.dumps(dict(sheet='capture',steps=[before,a],matchedTrial=checked)))
                return viewer.trial_key(root,'capture')
            self.assertEqual(trial(),after['key'])
            self.assertIsNone(viewer.trial_key(root, 'capture', candidate=True))
            (root/'candidate-steps.json').write_bytes((root/'trial-steps.json').read_bytes())
            self.assertEqual(viewer.trial_key(root, 'capture', candidate=True), after['key'])
            self.assertIsNone(trial(checked=None))
            self.assertEqual(viewer.trial_key(root, 'capture', candidate=True), after['key'])
            self.assertIsNone(trial(checked=dict(match,checked=names[:-1])))
            self.assertIsNone(trial(dict(after,cameras={'0':'shift'})))
            self.assertIsNone(trial(dict(after,range={'0':2})))
            self.assertIsNone(trial(dict(after,sheet='other')))
            self.assertIsNone(trial(dict(after,neutralGlb={'viewerMesh':'c'*16})))
            self.assertIsNone(trial(checked=dict(match,before='c'*16)))
            self.assertIsNone(viewer.trial_key(root,'other'))
            # Keep the same matched close-up accessible after the update
            # replaces the current export. Never pair an unrelated result.
            before['neutralGlb']={'viewerMesh':before['key']}
            def promoted(item):
                (root/'work-steps.json').write_text(json.dumps(dict(sheet='capture',updated='moved',steps=[item])))
                self.assertIsNone(trial())
                return viewer.trial_key(root, 'capture', earlier=True)
            self.assertEqual(promoted(after), before['key'])
            # A change to the calibration program alone may have yielded
            # identical numeric inputs. Only the exact recorded producer can match.
            changed=dict(after, calibration='another')
            self.assertIsNone(promoted(changed))
            after['generationCalibration']='another'
            self.assertEqual(promoted(changed), before['key'])
            self.assertIsNone(promoted(dict(changed,cameras={'0':'shift'})))
            self.assertIsNone(promoted(dict(changed,range={'0':0})))
            self.assertIsNone(promoted(dict(after,key='c'*16)))
            self.assertIsNone(promoted(dict(after,cameras={'0':'another axis'})))
            self.assertIsNone(promoted(dict(after,range={'0':3})))
            self.assertIsNone(promoted(dict(after,neutralGlb={'viewerMesh':'e'*16})))
            before['neutralGlb']={'viewerMesh':'wrong'}
            self.assertIsNone(promoted(after))
