"""A fourth subject with conflicting hidden interiors and no private captures."""

from pathlib import Path
import tempfile
import importlib.util
import json
import sys
import unittest
from unittest.mock import patch
import numpy as np
import cv2

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "proof/81-sculpt"
sys.path[:0] = [str(ROOT / "pipeline"), str(STUDY)]
from sculpt.job import run  # noqa: E402
from sculpt.calibrate import align  # noqa: E402
from sculpt.evidence import decode  # noqa: E402
from sculpt.store import digest  # noqa: E402
import reel  # noqa: E402


class ControlTest(unittest.TestCase):
    def setUp(self):
        self.recipe = json.loads((STUDY / "reel.json").read_text())
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.bank = Path(self.temp.name)

    def test_ten_observations_cannot_see_stop(self):
        for (a, x, _), (b, y, _) in zip(
            reel.observe(self.recipe), reel.observe(self.recipe, True), strict=True
        ):
            if a.name == "Axial":
                self.assertEqual((a.valid != b.valid).sum(), 540)
            else:
                for left, right in [
                    (a.valid, b.valid),
                    (a.normal, b.normal),
                    (a.z, b.z),
                    (x, y),
                ]:
                    np.testing.assert_array_equal(left, right)

    def test_no_withheld_anchor(self):
        with self.assertRaisesRegex(ValueError, "Withheld"):
            align([], [], ["Axial"], self.recipe["fit"], [], 1)

    def test_public_reel_via_the_same_three_png_inputs_as_the_trials(self):
        recipe = self.recipe
        recipe["layout"] = [5, 2]
        recipe["cameras"] = recipe["cameras"][:10]
        recipe["stages"] = recipe["stages"][:3]
        recipe["inputs"] = {}
        recipe["absolute"] = False
        # An oblique can show more depth than the object's upright height.
        recipe["range"] = 1.4
        spacing = recipe["range"] / 224
        images = {"sheet": [], "depth": [], "normal": []}
        targets = []
        for spec, (o, rgb, _) in zip(
            recipe["cameras"], reel.observe(recipe), strict=True
        ):
            targets.append(o)
            spec["span"] = np.ptp(np.nonzero(o.valid)[0]) / o.camera.scale
            images["sheet"].append(rgb[:, :, ::-1])
            depth = np.round(128 + o.z / spacing)
            self.assertTrue(((depth[o.valid] > 8) & (depth[o.valid] <= 255)).all())
            images["depth"].append(np.where(o.valid, depth, 0).astype("uint8"))
            normal = np.round(127.5 + o.normal * [-127.5, 127.5, 127.5])
            normal[~o.valid] = 0
            images["normal"].append(normal[:, :, ::-1].astype("uint8"))
        files = []
        for name, cells in images.items():
            path = self.bank / (name + ".png")
            atlas = np.vstack([np.hstack(cells[:5]), np.hstack(cells[5:])])
            self.assertTrue(cv2.imwrite(str(path), atlas))
            recipe["inputs"][name] = digest(path.read_bytes())
            files.append(path)
        for target, (o, _, _) in zip(targets, decode(files, recipe), strict=True):
            np.testing.assert_array_equal(target.valid, o.valid)
            np.testing.assert_allclose(
                target.z[o.valid], o.z[o.valid], atol=0.5 * spacing + 1e-6
            )
            np.testing.assert_allclose(
                target.normal[o.valid], o.normal[o.valid], atol=0.009
            )
        report = run(recipe, self.bank, source=self.bank)
        self.assertIn("both", report["builds"])
        files[1].write_bytes(b"changed")
        gap = run(recipe, self.bank, plan=True, source=self.bank)
        self.assertEqual(gap["issues"], ["Changed " + str(files[1])])
        self.assertFalse(gap["stages"] or gap["providerRequests"])

    def test_holdout_and_reuse(self):
        self.recipe["stages"] = self.recipe["stages"][:1]
        with patch("socket.socket.connect", side_effect=AssertionError("network")):
            first = run(self.recipe, self.bank, adapter=reel.observe)
            again = run(self.recipe, self.bank, adapter=reel.observe)
        self.assertEqual(first["builds"], again["builds"])
        self.assertTrue(all(s["state"] == "reuse" for s in again["stages"]))
        entry = json.loads(
            (self.bank / "review" / (first["builds"]["strict"] + ".json")).read_bytes()
        )
        self.assertEqual(
            [f["name"] for f in entry["frames"] if not f["used"]],
            ["New angle", "Axial"],
        )
        self.assertGreater(entry["stats"]["views"]["New angle"]["iou"], 0.9)
        self.assertGreater(entry["stats"]["views"]["Axial"]["outside"], 500)

    def test_withheld_rays_do_not_move_a_vertex_or_increase_support(self):
        self.recipe["stages"] = self.recipe["stages"][:3]

        def altered(recipe):
            for o, rgb, data in reel.observe(recipe):
                if o.name not in recipe["fit"]:
                    from dataclasses import replace

                    o = replace(o, z=o.z + 0.3, normal=-o.normal)
                yield o, rgb, data

        def result(adapter):
            row = run(self.recipe, self.bank, adapter=adapter)
            path = self.bank / "review" / (row["builds"]["both"] + ".json")
            return json.loads(path.read_text())

        original, changed = result(reel.observe), result(altered)
        self.assertEqual(original["glb"], changed["glb"])
        self.assertNotEqual(
            original["stats"]["views"]["Axial"], changed["stats"]["views"]["Axial"]
        )

    def test_catalog_uses_verified_manifests(self):
        self.recipe["stages"] = self.recipe["stages"][:1]
        row = run(self.recipe, self.bank, adapter=reel.observe)
        spec = importlib.util.spec_from_file_location(
            "sculpt_review", ROOT / "proof/80-surface/serve.py"
        )
        server = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(server)
        server.SCULPT = self.bank / "review"
        key = row["builds"]["strict"]
        name = key + ".json"
        (server.SCULPT / "catalog" / name).write_text("{}")
        (entry,) = server.sculpt_catalog()
        self.assertEqual(
            (entry["key"], entry["fitCount"], entry["views"]), (key, 10, 12)
        )
        (server.SCULPT / name).write_text("{}")
        self.assertEqual(server.sculpt_catalog(), [])

    def test_workspace_uses_an_explicit_identified_report(self):
        spec = importlib.util.spec_from_file_location(
            "sculpt_projects", ROOT / "proof/80-surface/serve.py"
        )
        viewer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(viewer)
        viewer.REFERENCES = self.bank
        self.assertEqual(viewer.active_projects(), [])
        token = "a"*64
        catalogue = {
            "orla": {"h3-orbitSelected": {"locks": token}},
            "unpublished": {"h3-orbitSelected": {"results": "b"*64}},
            "older": {"h3-test": {"locks": "c"*64}},
            "broken": {"h3-orbitSelected": {"locks": "../invalid"}},
        }
        (self.bank / "catalog.json").write_text(json.dumps(catalogue))
        self.assertEqual(viewer.active_projects(), [dict(name="orla",report=token)])
        viewer.SCULPT = self.bank
        viewer.HERE = self.bank / "80-surface"
        pin = self.bank / "83-body/orbit-quality.json"
        pin.parent.mkdir()
        package = b'{"schema":1}'
        sha = viewer.sha256(package).hexdigest()
        info = dict(schema=1, report=token, quality=sha, run="ten")
        pin.write_text(json.dumps(info))
        self.assertNotIn("quality", viewer.study_keys())
        (self.bank / (sha + ".json")).write_bytes(package)
        self.assertEqual(viewer.study_keys()["quality"], info)
        pin.write_text(json.dumps(dict(info, report="e"*64)))
        self.assertNotIn("quality", viewer.study_keys())
        pin.write_text(json.dumps(info))
        (self.bank / (sha + ".json")).write_bytes(b"{}")
        self.assertNotIn("quality", viewer.study_keys())

        # A current front comparison is optional, content addressed and
        # bound to the exact selected archive and subject.
        score={"clean":{"count":5}}
        book=dict(subject="orla",front=dict(archive=token,choice="clean",
                  methods={"clean":{}},consistency=score))
        payload=json.dumps(book).encode()
        key=viewer.sha256(payload).hexdigest()
        q=dict(schema=1,archive=token,run="clean",report=key)
        p=pin.with_name("front-selection.json")
        p.write_text(json.dumps(dict(review=q,rows=score)))
        def projects():
            return viewer.study_keys()["projects"][0]
        self.assertNotIn("front",projects())
        f=self.bank/(key+".json")
        f.write_bytes(payload)
        self.assertEqual(projects()["front"],dict(report=key,run="clean"))
        for bad in (dict(q,report="../other"),dict(q,archive="f"*64),dict(q,run="original")):
            p.write_text(json.dumps(dict(review=bad,rows=score)))
            self.assertNotIn("front",projects())
        p.write_text(json.dumps(dict(review=q,rows={})))
        self.assertNotIn("front",projects())
        p.write_text(json.dumps(dict(review=q,rows=score)))
        f.write_bytes(payload+b" ")
        self.assertNotIn("front",projects())

        # Prefer the inspected single capture only when its measurements agree.
        f.write_bytes(payload)
        probes=dict(image="9"*64,report="e"*64,methods={"confirm":{}})
        single=dict(subject="orla",studies=dict(orbitSelected="2"*64),front=dict(
            archive="2"*64,choice="confirm",methods={"joint":{},"confirm":{}},
            relief=probes,sensors=dict(source=probes["image"])))
        data=json.dumps(single).encode()
        token=viewer.sha256(data).hexdigest()
        choice=dict(schema=1,archive="2"*64,run="confirm",report=token)
        updated=p.with_name("feather-relief.json")
        updated.write_text(json.dumps(dict(probes,review=choice)))
        self.assertEqual(projects()["front"]["run"],"clean")
        (self.bank/(token+".json")).write_bytes(data)
        self.assertEqual(projects()["front"],dict(report=token,run="confirm",compare="joint"))
        edges = dict(source=probes["image"])
        enriched = json.dumps(dict(single,front=dict(single["front"],edges=edges))).encode()
        enriched_id = viewer.sha256(enriched).hexdigest()
        measurements = updated.with_name("feather-edges.json")
        measurements.write_text(json.dumps(dict(parent=token,review=dict(choice,report=enriched_id),edges=edges)))
        self.assertEqual(projects()["front"]["report"],token)
        path = self.bank / (enriched_id+".json")
        path.write_bytes(enriched)
        self.assertEqual(projects()["front"]["report"],enriched_id)
        path.write_bytes(enriched+b" ")
        self.assertEqual(projects()["front"]["report"],token)
        updated.write_text(json.dumps(dict(probes,image="6"*64,review=choice)))
        self.assertEqual(projects()["front"]["run"],"clean")

    def test_front_menu_is_bound_to_subject_measurements_and_installed_exports(self):
        spec = importlib.util.spec_from_file_location("sculpt_front_menu", ROOT / "proof/80-surface/serve.py")
        viewer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(viewer)
        folder=self.bank
        def put(record):
            body=json.dumps(record).encode()
            key=viewer.sha256(body).hexdigest()
            (folder/(key+".json")).write_bytes(body)
            return key
        photo="a"*64
        mesh="e"*64+".glb"
        build=put(dict(glb=mesh))
        quality=put(dict(schema=1))
        data=dict(build=build,mesh=mesh)
        record=dict(build=build,quality=quality)
        names=["previous","candidate","control"]
        base=dict(sensors=dict(source=photo),archive="1"*64,job="job",samples="b"*64)
        book=dict(front=base,subject="orla")
        report=dict(book,front=dict(base,methods=dict.fromkeys(names,record),
                       balance=dict.fromkeys(names,data),choice="candidate"))
        key=put(report)
        entry=dict(report="9"*64,run="older")
        settings=dict(schema=1,source=photo,samples=base["samples"],methods=dict.fromkeys(names,data),
                      report=key,choice="candidate")
        (folder/"front-menu.json").write_text(json.dumps([
            dict(file="../secret",label="No",compare="control"),
            dict(file="trial",label="Trial",compare="control")]))
        path=folder/"trial.json"
        path.write_text(json.dumps(settings))
        with patch.object(viewer,"SCULPT",folder),patch.object(viewer,"REFERENCES",folder):
            def menu():
                return viewer.front_menu(folder,entry,book)
            self.assertEqual(menu(),entry)
            (folder/mesh).write_bytes(b"mesh")
            self.assertEqual(menu()["report"],key)
            self.assertEqual(menu()["studies"][0]["quality"],quality)
            for updates in [dict(source="b"*64),dict(samples="c"*64),dict(report=put(dict(report,subject="other"))),
                            dict(choice="control"),dict(methods={})]:
                path.write_text(json.dumps(dict(settings,**updates)))
                self.assertEqual(menu(),entry)
            path.write_text(json.dumps(settings))
            (folder/(quality+".json")).write_bytes(b"{}")
            self.assertEqual(menu(),entry)

    def test_witness_cannot_seed_fit(self):
        self.recipe["stages"] = self.recipe["stages"][-1:]
        with self.assertRaisesRegex(ValueError, "Witness"):
            run(self.recipe, self.bank, adapter=reel.observe, plan=True)

    def test_missing_private_file_is_not_a_request(self):
        r = json.loads((STUDY / "orla.json").read_text())
        with patch("socket.socket.connect", side_effect=AssertionError("network")):
            for plan in [False, True]:
                report = run(r, self.bank, plan=plan)
                self.assertEqual(len(report["issues"]), 3)
                self.assertTrue(any("orla/depth.png" in x for x in report["issues"]))
                self.assertFalse(report["providerRequests"])
                self.assertEqual(list(self.bank.iterdir()), [])
