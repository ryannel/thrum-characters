"""Orla notebook tests. All receipts, API calls and transport stay in a temporary directory."""
import base64
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import numpy as np
from PIL import Image, PngImagePlugin

ROOT = Path(__file__).resolve().parents[1]
BODY = ROOT / "proof/83-body"
ARCHIVE = ROOT / ".cache/body83/realism/feather48"

with patch.object(sys, "path", [str(BODY), str(ROOT / "pipeline"), *sys.path]), patch.dict(os.environ):
    import h3_drive as drive
    import h3_drive_plan as d
    import h3_drive_pod as pods
    import h3_drive_review as review
    import h3_drive_worker as worker
    import h3_session as controller
    import pod_spend
    import h3_field_return
    import h3_body


def png(size=(64, 96), colour="navy"):
    buf = io.BytesIO()
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("author", "remove me")
    Image.new("RGB", size, colour).save(buf, "PNG", pnginfo=metadata)
    return buf.getvalue()


class Provider:
    """An in-memory RunPod response with direct SSH and no real credentials."""
    def __init__(self):
        self.pod = None
        self.calls = []
        self.lost_response = False
        self.refuse_deletion = False

    def request(self, method, path, body=None):
        self.calls.append((method, path))
        if (method, path) == ("GET", "catalog/gpus"):
            return dict(gpus=[dict(id=controller.GPU, secure=True, manufacturer="NVIDIA", memory=48, price=dict(secure=.59))])
        if method == "GET" and path.startswith("catalog/datacenters"):
            return dict(dataCenters=[dict(id=controller.DC, podDiskPrice=dict(containerDiskPerGbMonth=.10),
                        gpuAvailability=[dict(id=controller.GPU, availability="MEDIUM")])])
        if (method, path) == ("GET", "pods"):
            return dict(pods=[self.pod] if self.pod else [])
        if (method, path) == ("POST", "pods"):
            if self.pod or body["dataCenterIds"] != [controller.DC] or body["gpu"]["id"] != controller.GPU:
                raise AssertionError("Unexpected rental")
            self.pod = dict(body, id="simulation", status="RUNNING", cost=.59, dataCenterId=controller.DC,
                            createdAt=controller.now().isoformat(), ssh=dict(direct=True))
            if self.lost_response:
                raise TimeoutError("Lost simulated response")
            return dict(id="simulation")
        if path != "pods/simulation":
            raise AssertionError("Unexpected provider path")
        if method == "PATCH":
            self.pod.update(body)
        elif method == "DELETE":
            if self.refuse_deletion:
                raise TimeoutError("Unknown delete receipt")
            self.pod = None
        elif method != "GET":
            raise AssertionError("Unexpected call")
        return self.pod


class Transport:
    """A fake SSH endpoint. Never execute a shell or put a file on a network."""
    def __init__(self):
        self.state = "Ready"
        self.commands, self.sent, self.received = [], [], []
        self.corrupt = False
        self.archived = False

    def call(self, cmd, **kwargs):
        self.commands.append(cmd)
        if cmd.startswith("if grep"):
            return "Ready 93" if self.state == "Ready" and "setup.started" in cmd else self.state
        return ""

    def send(self, paths, dest=""):
        self.sent.append(([p.name for p in paths], dest))

    def receive(self, name, files, local):
        self.received.append(tuple(files))
        plan = d.signed_plan(name)
        if files == d.RENDER:
            graph = d.graph_for(name, plan["study"])
            if self.corrupt:
                graph["RandomNoise.0"]["inputs"]["noise_seed"] += 1
            (local / "graph.json").write_bytes(d.encode(graph))
            if self.archived:
                shutil.copyfile(ARCHIVE / "image.png", local / "image.png")
            else:
                (local / "image.png").write_bytes(png(tuple(plan["study"]["size"])))
            record = dict(variant=name, study=plan["study"], inputs=plan["inputs"], seed=plan["study"]["seed"],
                          design=None if plan["study"]["view"]=="image" else d.h3.DESIGN,
                          sha256=d.h3.digest(local / "image.png"), seconds=1.5,
                          graph=d.h3.digest(local / "graph.json"), size=plan["study"]["size"],
                          modelLock=plan["files"]["h3-models.json"], extensions=plan["files"]["h3-turn-models.json"])
            (local / "receipt.json").write_bytes(d.encode(record))
        elif self.archived:
            for file in files:
                base = ARCHIVE.parent.parent / "turn/feather48/samples" if file in d.SAMPLES else ARCHIVE / "observations"
                shutil.copyfile(base / file, local / file)
        else:
            # Exercise the real map verifier, including the foreground control and registered grids.
            record = d.read(d.folder(name) / "receipt.json")
            data = dict(pose=np.zeros((63, 3), "f"))
            for k, shape in (("", (1023, 682, 3)), ("_crop", (1024, 768, 3)), ("_control", (1024, 768, 3))):
                for task in ("normal", "pointmap"):
                    data[task+k] = np.zeros(shape, "f")
            np.savez_compressed(local / "fields.npz", **data)
            meta = dict(image=record["sha256"], view="front", models=record["extensions"],
                        sha256=d.h3.digest(local / "fields.npz"), regions=d.grids(record["size"]),
                        seconds=dict(normal=1, pointmap=1, pose=1))
            (local / "fields.json").write_bytes(d.encode(meta))


class Notebook(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(patch.dict(os.environ, THRUM_OFFLINE="1"))
        self.enterContext(patch.object(sys, "path", [str(BODY), str(ROOT / "pipeline"), *sys.path]))
        self.base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(d, "HOME", self.base / "drive"))
        self.enterContext(patch.object(review.bank, "BANK", self.base / "viewer"))
        self.enterContext(patch.object(review, "BANK", self.base / "viewer/review"))
        self.provider, self.link = Provider(), Transport()
        for module in (controller, pods.h3_pod):
            self.enterContext(patch.object(module, "api", self.provider.request))
        self.enterContext(patch.object(pods, "Connection", return_value=self.link))
        self.enterContext(patch.object(controller, "estimate", lambda: pod_spend.estimate(self.base)))
        # Leave subprocess.run intact for the local projector and native build checks.
        self.enterContext(patch.object(controller, "sp", run=self.fake_keygen))
        if not self._testMethodName.startswith("test_private_archived"):
            self.enterContext(patch.object(d, "assets", self.fake_assets))
            self.enterContext(patch.object(d, "pose", self.fake_pose))
        past = self.base / "orbit"
        past.mkdir()
        t = datetime.now(timezone.utc) - timedelta(days=1)
        for file in ("requested.json", "pod.json"):
            (past / file).write_bytes(d.encode(dict(id="prior", name="prior")))
        (past / "billing.json").write_bytes(d.encode(dict(name="prior", createdAt=t.isoformat(),
            stopAt=(t + timedelta(hours=2)).isoformat(), status="RUNNING", dataCenterId=controller.DC, cost=.59)))
        (past / "deleted.json").write_bytes(d.encode(dict(id="prior", verified=(t+timedelta(minutes=40)).isoformat())))

    def fake_keygen(self, command, **kwargs):
        self.assertEqual(command[0], "ssh-keygen")
        key = Path(command[command.index("-f") + 1])
        key.with_suffix(".pub").write_text("simulated-public-key")

    def fake_assets(self, source, face_ref=""):
        path = d.HOME / "inputs"
        return (d.put(path / "signed.png", png()),
                d.reference("face", face_ref) if face_ref else d.put(path / "detail.png", png(colour="green")))

    def fake_pose(self, view, pose_ref=""):
        return d.reference("pose", pose_ref) if pose_ref else d.put(d.HOME / "guides" / (view+".png"), png(colour="grey"))

    def online(self, action, **kwargs):
        # Both controller API references, SSH and key creation are isolated above.
        with patch.dict(os.environ, THRUM_OFFLINE=""):
            return pods.run(action, **kwargs)

    def rent(self):
        ticket = self.online("quote")["quote"]["code"]
        self.online("start", ticket=ticket, confirm=pods.START)
        self.session = pods.current().name
        self.online("install", session=self.session)
        self.online("progress", session=self.session)
        self.assertEqual(pods.snapshot()["setup"], "Ready")
        self.assertEqual(self.link.sent[0], (list(d.WORKER), ""))

    def launch(self, plan):
        return self.online("render", session=self.session, job=plan["job"], confirm=plan["graph"])

    def test_run_all_only_opens_local_inputs_and_never_uses_an_online_action(self):
        for action in ("open", "prepare"):
            self.assertTrue(drive.process(action, {})["ok"])
        self.assertEqual(self.provider.calls, [])
        self.assertEqual(self.link.sent, [])
        for action in pods.ONLINE:
            result = drive.process(action, {})
            self.assertFalse(result["ok"])
            self.assertIn("disabled", result["message"])
        self.assertEqual(self.provider.calls, [])
        self.assertEqual(self.link.sent, [])
        self.assertNotIn("sensitive", drive.describe_error(RuntimeError("RunPod GET X 400: sensitive")))
        self.assertNotIn("sensitive", drive.describe_error(TimeoutError("sensitive")))

    def test_resolutions_only_change_canvas_and_output(self):
        plans = [d.prepare(resolution=k) for k in d.SIZES]
        self.assertEqual(plans[0], d.prepare())
        self.assertEqual(len({p["job"] for p in plans}), 3)
        self.assertEqual(len({p["graph"] for p in plans}), 3)
        expected = []
        for plan, size in zip(plans, ((1664,2496), (3328,4992), (5632,8448)), strict=True):
            self.assertTrue(all(v % 32 == 0 for v in size))
            graph = d.graph_for(plan["job"], plan["study"])
            self.assertEqual(plan["study"]["size"], list(size))
            self.assertEqual(plan["inputs"], plans[0]["inputs"])
            self.assertEqual(plan["study"]["guides"], ["signed.png", "pose.png", "detail.png"])
            node = graph["MiniMaxH3ImageConditioning.0"]["inputs"]
            self.assertEqual((node.pop("width"), node.pop("height")), size)
            graph["SaveImage.0"]["inputs"].pop("filename_prefix")
            expected.append(graph)
        self.assertEqual(expected[0], expected[1])
        self.assertEqual(expected[0], expected[2])
        self.assertEqual(d.grids(d.SIZES["detail"]), h3_field_return.REGIONS)
        with self.assertRaises(ValueError):
            d.prepare(resolution="arbitrary")

    def test_inputs_stay_covered_and_ordered(self):
        self.assertEqual(set(d.SOURCES), {"sheet", "simple", "panel", "local"})
        with self.assertRaises(ValueError):
            d.prepare(source="head")
        for view in d.CAMERAS:
            text = d.wording(view, "sheet", d.LOOK, d.LIGHT)
            self.assertIn("adult woman", text)
            self.assertIn("opaque", text)
            self.assertIn("swim top", text)
            self.assertIn("swim briefs", text)
            self.assertIn("hairless", text.lower())
            self.assertEqual("<Picture 3>" in text, view == "front")
        for text in ("nude", "body paint", "see-through", "teen", "replace <Picture 1>"):
            with self.assertRaises(ValueError):
                d.prepare(direction=text)
        with self.assertRaisesRegex(ValueError, "covered front"):
            d.prepare(view="left")
        with self.assertRaisesRegex(ValueError, "saved notebook take"):
            d.folder("../another-input")

    def test_local_import_explicit_clean_and_bound_to_role(self):
        data = base64.b64encode(png()).decode()
        with self.assertRaises(ValueError):
            d.add_reference("face", data, False)
        with self.assertRaises(ValueError):
            d.add_reference("whole", data, True)
        with self.assertRaises(ValueError):
            d.reference("face", "../outside")
        face = d.add_reference("face", data, True)
        drive.local("add",dict(role="face",orla=True,content=data,filename="private/studio head.png"))
        self.assertEqual(drive.state()["referenceNames"][face],"studio head.png")
        self.assertNotIn(b"remove me", d.reference("face", face).read_bytes())
        with self.assertRaises(FileNotFoundError):
            d.reference("pose", face)
        pose = d.add_reference("pose", base64.b64encode(png(colour="grey")).decode(), True)
        plan = d.prepare(source="local", pose_ref=pose, face_ref=face)
        self.assertEqual(plan["study"]["guides"], ["signed.png", "pose.png", "local.png"])
        self.assertEqual(plan["inputs"]["local.png"], face)
        self.assertEqual(plan["inputs"]["pose.png"], pose)
        self.assertEqual(self.provider.calls, [])
        self.assertEqual(self.link.sent, [])
        self.rent()
        d.reference("pose", pose).write_bytes(png(colour="black"))
        calls = self.provider.calls.copy()
        with self.assertRaisesRegex(ValueError, "reference changed"):
            self.launch(plan)
        self.assertEqual(self.provider.calls, calls)
        self.assertEqual(len(self.link.sent), 1)

    def test_old_preview_hidden_and_prepared_take_fails_closed(self):
        plan = d.prepare()
        root = d.folder(plan["job"])
        old = d.folder("drive_front_717b8e6ddbe5e3ab")
        d.put(old / "plan.json", d.encode({"schema": 1}))
        self.assertEqual([x["job"] for x in drive.list_takes()], [plan["job"]])
        with self.assertRaisesRegex(ValueError, "Older preview"):
            d.signed_plan(old.name)
        self.rent()
        calls = self.provider.calls.copy()
        with self.assertRaisesRegex(ValueError, "exact preview"):
            self.online("render", session=self.session, job=plan["job"], confirm="old-graph")
        with self.assertRaisesRegex(ValueError, "local receipts"):
            self.online("render", session="other", job=plan["job"], confirm=plan["graph"])
        (root / "inputs/pose.png").write_bytes(png(colour="purple"))
        with self.assertRaisesRegex(ValueError, "ordered references"):
            self.launch(plan)
        self.assertEqual(self.provider.calls, calls)
        self.assertEqual(len(self.link.sent), 1)

    def test_manual_rental_is_separate_from_agent_spend(self):
        # Even with an exhausted research allowance, the owner can choose a rental.
        past = self.base / "orbit"
        obj = d.read(past/"billing.json")
        (past/"billing.json").write_bytes(d.encode(dict(obj,cost=20)))
        old = pod_spend.estimate(self.base)
        self.assertLess(old["remainingUSD"],0)
        choice, = self.online("offers",minutes=45)["offers"]
        self.assertFalse(any(m=="POST" for m,_ in self.provider.calls))
        self.assertEqual(choice["gpu"],controller.GPU)
        args = dict(ticket=choice["code"],confirm=choice["confirm"])
        with self.assertRaises(ValueError):
            self.online("rent",minutes=120,**args)
        with self.assertRaises(ValueError):
            self.online("rent",minutes=45,ticket="old",confirm=choice["confirm"])
        with self.assertRaises(ValueError):
            self.online("rent",minutes=45,ticket=choice["code"],confirm="Rent H100")
        self.online("rent",minutes=45,**args)
        folder = pods.current()
        req = d.read(folder/"requested.json")
        self.assertEqual(req["manualMinutes"],45)
        self.assertEqual(datetime.fromisoformat(req["stopAt"])-datetime.fromisoformat(req["requested"]),
                         timedelta(minutes=45))
        self.assertIsNone(controller.MANUAL_MINUTES)
        with self.assertRaises(ValueError):
            self.online("rent",minutes=45,**args)
        self.online("status",session=folder.name)
        self.assertEqual(self.provider.pod["stopAt"],req["stopAt"])
        self.assertEqual(sum(m=="POST" for m,_ in self.provider.calls),1)
        self.online("delete",session=folder.name,confirm=req["name"])
        after = pod_spend.estimate(self.base)
        self.assertTrue(after["verifiedClosed"])
        self.assertEqual(old["remainingUSD"],after["remainingUSD"])

    def test_playground_pictures_seed_and_job_isolation(self):
        files = [dict(filename="../"+colour+".png", content=base64.b64encode(png(colour=colour)).decode())
                 for colour in ("blue", "green", "red")]
        reply = drive.process("upload", dict(files=files))
        self.assertTrue(reply["ok"], reply.get("message"))
        keys = reply["keys"]
        self.assertEqual(len(keys), 3)
        self.assertEqual(reply["referenceNames"][keys[0]], "blue.png")
        self.assertFalse(reply["references"]["face"])
        self.assertFalse(drive.process("upload", dict(files=files+files))["ok"])
        opts = dict(kind="custom", prompt="Three flowers in a vase.", source="image", refs=keys,
                    seed=987654321, resolution="draft", shape="Square")
        plan = d.prepare(**opts)
        self.assertEqual(list(plan["inputs"].values()), [k.split(":")[1] for k in keys])
        self.assertEqual(d.graph_for(plan["job"],plan["study"])["RandomNoise.0"]["inputs"]["noise_seed"],opts["seed"])
        self.assertEqual(plan, d.signed_plan(plan["job"]))
        for seed in (-1, 2**31, True):
            with self.assertRaises(ValueError):
                d.prepare(**dict(opts, seed=seed))
        with self.assertRaises(ValueError):
            d.prepare(seed=opts["seed"])
        self.assertFalse(self.provider.calls)
        self.rent()
        self.launch(plan)
        for action in ("progress", "collect"):
            with self.assertRaisesRegex(ValueError,"active job changed"):
                self.online(action,session=self.session,job="other")
            self.online(action,session=self.session,job=plan["job"])
        self.assertEqual(d.verified(plan["job"]),plan)

    def test_image_preview_collection_and_reuse_as_front_face(self):
        options = dict(kind="head", prompt="Clothed adult portrait", source="image", refs=[],
                       seed=12345, resolution="draft", shape="Square")
        plan = d.prepare(**options)
        self.assertEqual(plan["study"]["guides"],[])
        self.assertFalse(self.provider.calls)
        self.rent()
        self.launch(plan)
        self.online("collect",session=self.session)
        job = plan["job"]
        self.assertEqual(drive.review(job)["review"]["view"],"image")
        with self.assertRaisesRegex(ValueError,"body capture"):
            self.online("measure",session=self.session,job=job)
        digest = drive.local("as_face",dict(key=job))["reference"]
        new = d.prepare(source="local",face_ref=digest)
        self.assertEqual(new["inputs"]["local.png"],d.h3.digest(d.folder(job)/"image.png"))
        more = d.prepare(**dict(options,refs=[job,digest],shape="Wide",kind="sheet"))
        self.assertEqual(more["inputs"],dict.fromkeys(["ref1.png","ref2.png"],digest))
        self.assertEqual(d.signed_plan(more["job"]),more)
        with self.assertRaisesRegex(ValueError,"picture number"):
            d.prepare(**dict(options,prompt="Use <Picture 1>"))
        (d.folder(more["job"])/"inputs/ref2.png").write_bytes(png())
        with self.assertRaisesRegex(ValueError,"Changed image plan"):
            d.signed_plan(more["job"])

    def test_quote_recovery_status_and_confirmed_delete(self):
        offer = self.online("quote")["quote"]
        self.assertAlmostEqual(offer["hourly"], .615)
        for actual, confirm in ((offer["code"], "yes"), ("stale", pods.START)):
            with self.assertRaises(ValueError):
                self.online("start", ticket=actual, confirm=confirm)
        with patch.object(controller, "now", return_value=controller.now()+timedelta(seconds=301)):
            with self.assertRaisesRegex(ValueError, "Refresh the quote"):
                self.online("start", ticket=offer["code"], confirm=pods.START)
        self.assertNotIn(("POST", "pods"), self.provider.calls)
        self.provider.lost_response = True
        with self.assertRaises(TimeoutError):
            self.online("start", ticket=offer["code"], confirm=pods.START)
        state = pods.snapshot()
        self.assertEqual(state["state"], "Recover")
        session = state["session"]
        with self.assertRaisesRegex(ValueError, "Reconnect"):
            self.online("start", ticket=offer["code"], confirm=pods.START)
        self.online("recover", session=session)
        self.online("status", session=session)
        self.assertEqual(self.provider.calls.count(("POST", "pods")), 1)
        self.assertFalse(any(m == "PATCH" for m, _ in self.provider.calls))
        self.assertEqual(pods.snapshot()["state"], "RUNNING")
        with self.assertRaisesRegex(ValueError, "Confirm the pod"):
            self.online("delete", session=session, confirm="other")
        self.provider.refuse_deletion = True
        with self.assertRaises(TimeoutError):
            self.online("delete", session=session, confirm=state["name"])
        self.assertIsNotNone(pods.current())
        self.provider.refuse_deletion = False
        self.online("delete", session=session, confirm=state["name"])
        self.assertEqual(self.provider.calls[-1], ("GET", "pods/simulation"))
        self.assertIsNone(pods.current())
        self.assertTrue(pod_spend.estimate(self.base)["verifiedClosed"])
        with self.assertRaisesRegex(ValueError, "local receipts"):
            self.online("delete", session=session, confirm=state["name"])

    def test_duplicate_and_invalid_collection_never_regenerate(self):
        plan = d.prepare()
        self.rent()
        with self.assertRaisesRegex(ValueError, "already requested"):
            self.online("install", session=self.session)
        self.launch(plan)
        self.assertEqual(self.link.sent[-1], (plan["study"]["guides"], "ComfyUI/input/"))
        with self.assertRaisesRegex(ValueError, "previous task"):
            self.launch(plan)
        with self.assertRaisesRegex(ValueError, "pending work"):
            self.online("delete", session=self.session, confirm=pods.snapshot()["name"])
        with self.assertRaisesRegex(ValueError, "confirmed failed"):
            self.online("dismiss", session=self.session, confirm=plan["job"])
        self.link.corrupt = True
        with self.assertRaisesRegex(ValueError, "graph"):
            self.online("collect", session=self.session)
        self.assertIsNotNone(pods.snapshot()["active"])
        self.assertFalse((d.folder(plan["job"]) / "receipt.json").exists())
        self.link.corrupt = False
        self.online("collect", session=self.session)
        self.assertIsNone(pods.snapshot()["active"])
        with self.assertRaisesRegex(ValueError, "Already requested"):
            self.launch(plan)
        with self.assertRaisesRegex(ValueError, "Nothing pending"):
            self.online("collect", session=self.session)
        self.assertEqual(sum("nohup env/bin/python -u h3_drive_worker.py" in s for s in self.link.commands), 1)
        self.assertFalse(any(m == "PATCH" for m, _ in self.provider.calls))

    def test_interrupted_task_needs_positive_failure_and_keeps_receipt(self):
        plan = d.prepare()
        self.rent()
        self.launch(plan)
        with self.assertRaises(ValueError):
            self.online("interrupt", session=self.session, confirm="different")
        self.online("interrupt", session=self.session, confirm=plan["job"])
        self.assertIn("queue_running", self.link.commands[-1])
        self.link.state = "Unknown"
        with self.assertRaises(ValueError):
            self.online("dismiss", session=self.session, confirm=plan["job"])
        self.link.state = "Failed"
        self.online("dismiss", session=self.session, confirm=plan["job"])
        self.assertIsNone(pods.snapshot()["active"])
        with self.assertRaisesRegex(ValueError, "Already requested"):
            self.launch(plan)


    def test_map_collection_draft_selection_and_offline_export(self):
        plan = d.prepare()
        root = d.folder(plan["job"])
        self.rent()
        self.launch(plan)
        self.online("collect", session=self.session)
        render_time = d.read(root / "render-timing.json")
        self.assertEqual(render_time["render"], 1.5)
        self.assertEqual(render_time["setup"], 93)
        self.assertEqual(set(render_time), {"setup", "upload", "render", "download", "validation"})
        actual = d.h3.digest(root / "image.png")
        params = dict(session=self.session, job=plan["job"], inspected=actual)
        with self.assertRaisesRegex(ValueError, "exact photograph"):
            self.online("measure", **params, confirm="stale")
        with self.assertRaisesRegex(ValueError, "Detail"):
            self.online("measure", **params, confirm=actual, detail=True)
        self.online("measure", **params, confirm=actual)
        self.online("collect", session=self.session)
        self.assertEqual(d.verified(plan["job"], maps=True), plan)
        self.assertEqual(set(d.read(root / "measure-timing.json")),
                         {"setup", "upload", "pose", "normal", "pointmap", "download", "validation"})
        self.online("delete", session=self.session, confirm=pods.snapshot()["name"])
        calls = self.provider.calls.copy()
        expected = dict(key="a"*64, links={"Review": "http://127.0.0.1:5204/references/"}, warning=None)
        with patch.object(review, "publish", return_value=expected):
            with self.assertRaises(ValueError):
                review.select(plan["job"], "a"*64, [], "not checked")
            with self.assertRaises(ValueError):
                review.select(plan["job"], "b"*64, review.CHECKS, "wrong link")
            with self.assertRaises(ValueError):
                review.select("feather48", "a"*64, review.CHECKS, "archive")
            review.select(plan["job"], "a"*64, review.CHECKS, "test observation only")
            left = d.prepare(view="left", resolution="reference")
            self.assertEqual(left["anchor"], plan["job"])
            self.assertEqual(left["study"]["guides"], ["front.png", "pose.png"])
            self.assertEqual(left["inputs"]["front.png"], actual)
            path = Path(review.export()["path"])
            self.assertFalse(d.read(path)["approved"])
            self.assertEqual(len(d.read(path)["missing"]), 9)
            self.assertEqual(review.replay(path), expected["links"])
            for change in ({"approved":True}, {"front":"stale"}, {"missing":[]}):
                payload = d.encode(dict(d.read(path), **change))
                changed = d.put(path.with_name(d.sha(payload) + ".json"), payload)
                with self.assertRaises(ValueError):
                    review.replay(changed)
            for change in ({"auxiliary":True}, {"angle":[45, 0]}, {"checks":[]}, {"size":[640, 960]}):
                altered = d.read(path)
                altered["frames"][0].update(change)
                payload = d.encode(altered)
                changed = d.put(path.with_name(d.sha(payload) + ".json"), payload)
                with self.assertRaises(ValueError):
                    review.replay(changed)
            (root / "image.png").write_bytes(png())
            with self.assertRaises(ValueError):
                review.replay(path)
        self.assertEqual(self.provider.calls, calls)

    def test_face_links_unchanged_after_sorted_receipt(self):
        import h3_drive_front as view
        point = dict(x=.02, y=-.40, z=6.5, region="head")
        for key in ("joint", "confirm"):
            pin = dict(report="a"*64, run=key)
            methods = {key:dict(quality="b"*64)}
            original = view.sculpt_links(pin, methods, point)
            restored = view.sculpt_links(pin, methods, json.loads(d.encode(point)))
            self.assertEqual(original, restored)
            self.assertEqual(parse_qs(urlsplit(original["Quality"]).query)["qa"], ["b"*64])

    def test_depth_interval_and_unmeasured_pixels(self):
        from h3_drive_residual import compare, COLOURS
        z = np.zeros((1,6))
        target = np.array([[0., .002, -.00200001, .005, -.005001, np.nan]])
        valid = np.isfinite(target)
        row, rgb = compare(z, target, valid, margin=0)
        self.assertEqual((row["valid"], row["over2"], row["over5"]), (5, 3, 1))
        np.testing.assert_array_equal(rgb[0], COLOURS[[1,1,2,2,3,0]])
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            compare(z, target, np.ones_like(valid))
        with self.assertRaisesRegex(ValueError, "same valid camera"):
            compare(z.T, target, valid)

    def test_offsets_only_on_confirmed_detail_front_and_never_early_completion(self):
        plan = d.prepare()
        self.rent()
        before = len(self.link.sent)
        with self.assertRaisesRegex(ValueError, "extra windows"):
            self.online("render", job=plan["job"], session=self.session, offsets=True, confirm=plan["graph"])
        self.assertEqual(len(self.link.sent), before)
        self.launch(plan)
        self.online("collect", session=self.session)
        sha = d.h3.digest(d.folder(plan["job"]) / "image.png")
        for detail, match in [(True, "Detail"), (False, "extra windows")]:
            with self.assertRaisesRegex(ValueError, match):
                self.online("measure", session=self.session, job=plan["job"], inspected=sha,
                            confirm=sha, detail=detail, offsets=True)
        self.assertFalse((d.folder(plan["job"]) / "measure.json").exists())
        self.assertFalse(pods.pending(pods.current()))
        fake = dict(phase="measure", job=plan["job"], offsetWorker=d.offset_worker())
        with patch.object(pods, "pending", return_value=fake):
            self.link.state = "Working offsets"
            self.assertIn("four depth", pods.progress(self.link, pods.current()))
            self.assertIn("grep -qsx OFFSETS_FINISHED", self.link.commands[-1])

    def test_continuous_swim_top_and_briefs_are_measured_separately(self):
        mask = np.zeros((320, 260), bool)
        mask[35:105, 50:210] = True
        mask[175:280, 55:205] = True
        field = np.zeros((*mask.shape, 3), "f")
        field[:,:,2] = 1
        check = review.cover_edges(field, field[:,:,2], mask, np.ones_like(mask))
        self.assertEqual(list(check), ["Upper", "Waist", "Lower"])
        self.assertTrue(all(v["count"] > 30 for v in check.values()))
        for view in ("Front", "Left", "L 45", "Rear", "Right", "High"):
            query = parse_qs(urlsplit(review.href("a"*64, view, signed=True)).query)
            self.assertEqual(query["u"], [view if view in ("Front", "Left", "L 45", "Rear") else "Front"])
            self.assertEqual(query["v"], [view])

    def test_first_photo_review_finds_a_dark_edge_without_maps(self):
        import h3_edge_light as light
        scene = np.full((320,260,3),[200,161,131],dtype="uint8")
        scene[35:105,50:210] = scene[175:280,55:205] = [24,80,170]
        box = [0,0,260,320]
        self.assertIsNone(light.hint(scene, box))
        for band in (scene[31:35,50:210],scene[105:109,50:210]):
            band[:] = [133,94,64]
        original = scene.copy()
        result = light.hint(scene,box)
        self.assertEqual(result["part"],"Upper")
        self.assertGreater(result["dark"],200)
        self.assertTrue(np.array_equal(original,scene))
        file = self.base / "with-rim.png"
        Image.fromarray(scene).save(file)
        window = dict(box=box,size=[260,320])
        report = dict(key="b"*64,links={})
        frame = dict(box=box,images={})
        for measured in (False,True):
            if measured:
                frame["images"]["nearNormal"] = "example"
            light.inspect(report,file,frame,window,review.href)
            q = parse_qs(urlsplit(report["links"]["Photo rim"]).query)
            self.assertEqual(q["r"], ["nearNormal" if measured else "colour"])
            self.assertEqual(q["Z"], ["12"])
            self.assertEqual(q["z"], ["12" if measured else "1"])
            self.assertEqual(report["rim"],result)
        self.assertIsNone(light.hint(scene[:140], [0,0,260,140]))

    def test_worker_stops_on_graph_mismatch_before_execution(self):
        p = d.prepare()
        graph = d.graph_for(p["job"], p["study"])
        with patch.object(d.h3, "graph", return_value=graph), patch.object(d.h3, "render") as render:
            self.assertEqual(worker.check_graph(p["job"], p, {}), graph)
            graph["BasicScheduler.0"]["inputs"]["steps"] = 7
            with self.assertRaisesRegex(ValueError, "different graph"):
                worker.check_graph(p["job"], p, {})
            render.assert_not_called()

    @unittest.skipUnless(os.getenv("THRUM_DRIVE_ARCHIVE") == "1", "Optional private archive integration")
    def test_private_archived_turn(self):
        self.archive_case(False)

    @unittest.skipUnless(os.getenv("THRUM_DRIVE_ARCHIVE") == "1", "Optional private archive integration")
    def test_private_archived_offsets(self):
        self.archive_case(True)

    def archive_case(self, offsets):
        # Exercise the real receivers, maps, comparisons and sculpt handoff on a private
        # fixture. No invented receipts enter the working bank or any exported result.
        self.link.archived = True
        control = d.read(ARCHIVE / "receipt.json")
        original = d.read(ARCHIVE / "graph.json")
        rebuilt = d.graph_for("feather48", control["study"])
        self.assertEqual(d.graph_hash(original), d.graph_hash(rebuilt))
        plan = d.prepare(resolution="detail")
        self.assertEqual(plan["inputs"], control["inputs"])
        self.rent()
        self.launch(plan)
        self.online("collect", session=self.session)
        photo = drive.review(plan["job"])["review"]
        self.assertFalse(photo["mapped"])
        self.assertIn("free=1",photo["links"]["Photo rim"])
        self.assertEqual(photo["rim"]["part"],"Left")
        self.assertEqual((photo["rim"]["dark"],photo["rim"]["count"]),(86,232))
        self.online("measure", session=self.session, job=plan["job"], inspected=photo["sha"], confirm=photo["sha"],
                    detail=offsets, offsets=offsets)
        if offsets:
            self.assertIn("h3_drive_offsets.py", self.link.commands[-1])
            self.assertEqual(set(self.link.sent[-1][0]), set(d.offset_worker()))
        self.online("collect", session=self.session)
        self.online("delete", session=self.session, confirm=pods.snapshot()["name"])
        calls = self.provider.calls.copy()
        mapped = drive.review(plan["job"])["review"]
        self.assertTrue(mapped["mapped"])
        self.assertIn("r=nearNormal",mapped["links"]["Photo rim"])
        self.assertEqual(mapped["rim"],photo["rim"])
        self.assertIn("Waist", mapped["edges"])
        self.assertEqual(mapped["sha"], control["sha256"])
        if offsets:
            self.assertIn("One vs four offsets", mapped["links"])
            self.assertIn("Four offsets vs normal", mapped["links"])
            from h3_closure import read_build
            query = parse_qs(urlsplit(mapped["links"]["Depth difference"]).query)
            self.assertEqual(query["l"], ["matchedGap"])
            for side, expected in (("a",0), ("b",81199)):
                comparison = read_build(review.bank.BANK, query[side][0])
                self.assertEqual(comparison["geometryStudy"]["registration"]["matchedGap"]["over2"], expected)
                self.assertEqual(comparison["geometryStudy"]["colour"], control["sha256"])
            self.assertIn("Head", mapped["links"])
            self.assertIn("Other hand", mapped["links"])
            self.assertEqual(mapped["offsets"]["single"]["count"],112163)
            self.assertAlmostEqual(mapped["offsets"]["four"]["median"],2.8691,places=3)
            self.assertTrue(set(d.SAMPLES) <= set(d.pins(plan["job"])))
            self.assertFalse(set(d.TILES) & set(d.pins(plan["job"])))
        else:
            self.assertIsNone(mapped["offsets"])
        review.select(plan["job"], mapped["key"], review.CHECKS, "temporary local simulation")
        path = Path(review.export()["path"])
        self.assertEqual(review.replay(path), mapped["links"])
        self.assertEqual(self.provider.calls, calls)
        if os.getenv("THRUM_DRIVE_SCULPT") == "1":
            self.hollow_case(plan["job"], offsets, path)
        if offsets:
            book = d.folder(plan["job"]) / "samples.json"
            meta = d.read(book)
            meta["plan"]["jobs"]["pointmap1"]["dx"] = 0
            book.write_bytes(d.encode(meta))
            with self.assertRaisesRegex(ValueError,"source, plan"):
                d.verified(plan["job"], maps=True)

    def hollow_case(self, job, offsets, path):
        # Isolate test manifests, exports and caches. No provider or new observations.
        import h3_sample_audit as audit
        import h3_front_branch as branch
        import h3_drive_front as view
        home = self.base / "sculpt"
        with patch.object(audit, "BANK", review.bank.BANK), patch.object(audit, "HOME", home), \
                patch.object(branch, "HOME", home), patch.object(audit.review.front, "HOME", home):
            before = self.provider.calls.copy()
            result = drive.dispatch("hollow",dict(job=job))
            self.assertEqual(self.provider.calls,before)
            qs = parse_qs(urlsplit(result["links"]["Compare face"]).query)
            self.assertEqual(qs["run"],["confirm" if offsets else "joint"])
            self.assertEqual(qs["versus"],["joint" if offsets else "previous"])
            saved = audit.read_build(review.bank.BANK,qs["walk"][0])["front"]
            self.assertEqual(saved["order"],["previous","joint"] + (["four","confirm"] if offsets else []))
            self.assertEqual(saved["methods"]["joint"]["valid"],624446)
            self.assertEqual(saved["methods"]["joint"]["depth"][0],408626)
            edge = parse_qs(urlsplit(result["links"]["Cover edges"]).query)
            self.assertEqual(edge["walk"],qs["walk"])
            self.assertEqual(edge["region"],["torso"])
            self.assertLess(float(edge["x"][0]),0.)
            self.assertEqual(saved["edges"]["source"],d.pins(job)["image.png"])
            self.assertEqual(saved["edges"]["observed"]["Left"]["count"],204)
            self.assertEqual(saved["edges"]["models"]["joint"]["build"],saved["methods"]["joint"]["build"])
            self.assertAlmostEqual(saved["edges"]["models"]["joint"]["readings"]["Left"]["turn"]["edge"],8.99,2)
            if offsets:
                self.assertEqual(saved["methods"]["confirm"]["depth"][0],320329)
                self.assertEqual(saved["wider"]["confirm"]["regions"]["head"]["count"],148309)
            self.assertEqual(saved["job"],job)
            receipt = d.folder(job) / ("hollow-"+qs["walk"][0]+".json")
            self.assertEqual(d.read(receipt)["inputs"],d.pins(job))
            self.assertFalse("relief" in saved)  # No hard-coded landmarks from another take.
            self.assertEqual(view.saved_hollow(job, "x"*64), {})
            recovered = review.replay(path)
            for title, url in result["links"].items():
                self.assertEqual(recovered[title], url)
            self.assertEqual(self.provider.calls, before)
            model = audit.read_build(home, saved["methods"]["joint"]["build"])
            (home / "review" / model["glb"]).write_bytes(b"damaged temporary export")
            self.assertEqual(view.saved_hollow(job, saved["archive"]), {})


if __name__ == "__main__":
    unittest.main()
