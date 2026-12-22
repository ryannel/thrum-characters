"""Private offline GUI fixture. This client has no provider or SSH implementation."""
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import json
import os


class SimulatedClient:
    def __init__(self, studio, *, external=False):
        if os.getenv("THRUM_OFFLINE") != "1" or not os.getenv("THRUM_NOTEBOOK_FIXTURE"):
            raise RuntimeError("Only disposable offline tests may simulate a provider")
        self.studio = studio
        self.local = studio.client
        self.plan = studio.plan
        self.job = self.plan["job"]
        self.detail_job = "drive_front_0123456701234567"
        self.calls = []
        self.fallback = False
        self.ready_steps = 0
        self.data = deepcopy(studio.initial)
        self.data["takes"] = [dict(job=self.job, label="Front", view="front", resolution="draft", step=4)]
        self.pod = self.data["pod"]
        self.pod.update(eligible=True, session=None, name=None, active=None, state="Closed", setup="Idle")
        self.pod.pop("pod", None)
        ledger = self.pod["ledger"]
        if "error" in ledger or ledger.get("open") or not ledger.get("verifiedClosed") or ledger.get("remainingUSD", 0) < 1.7:
            ledger = self.pod["ledger"] = dict(estimateUSD=1.5, capUSD=10., remainingUSD=8.5,
                verifiedClosed=True, pods=[], latest=None, open=[])
            studio.demo = True
        if external:
            source = studio.root / ".cache/body83/geometry/active.json"
            if source.is_file():
                ledger = self.pod["ledger"] = json.loads(source.read_bytes())
                row = next(r for r in ledger["pods"] if r["session"] == "front-urgt")
            else:
                row = dict(gpu="NVIDIA H100 80GB HBM3", state="RUNNING", region="CA-MTL-1",
                           checked=stamp(), stopAt=stamp(120), estimate=1.23, hourly=4.415)
            ledger["open"] = [dict(row, job="Depth and normals · URGT", notebook=False, expired=False,
                                   live=False, ageSeconds=0, warning="")]
            studio.demo = True
            self.pod["eligible"] = False
        studio.client = self
        studio.offline = False
        studio.refresh(deepcopy(self.data))
        studio.enable()

    def __call__(self, root, action, **args):
        self.calls.append((action, args))
        self.studio.demo = True
        p = self.pod
        if action == "restore" and args["job"].startswith("drive_image_"):
            result = self.local(root, action, **args)
            return dict(result, **deepcopy(self.data))
        if action == "prepare" and args.get("view") == "image":
            result = self.local(root, action, **args)
            self.image = result["plan"]
            if not any(row["job"] == self.image["job"] for row in self.data["takes"]):
                self.data["takes"].append(next(row for row in result["takes"] if row["job"] == self.image["job"]))
            return dict(deepcopy(self.data), plan=self.image, images=result["images"])
        if action in ("upload","pictures"):
            result = self.local(root,action,**args)
            for key in ("references","referenceNames"):
                self.data[key] = result[key]
            return dict(result, **deepcopy(self.data))
        if hasattr(self,"image") and args.get("job") == self.image["job"]:
            job = self.image["job"]
            if action == "render":
                assert not p["active"] and args == dict(session="simulated",job=job,confirm=self.image["graph"])
                p.update(active=dict(job=job,phase="render",when=stamp()))
                self.data["takes"][-1]["step"] = 3
                return deepcopy(self.data)
            if action == "collect":
                assert p["active"]["job"] == job
                p.update(active=None)
                self.data["takes"][-1]["step"] = 2
                return dict(deepcopy(self.data),job=job)
            if action == "review":
                assert self.data["takes"][-1]["step"] == 2
                pictures = self.local(root,"pictures",refs=["portrait"])["images"]
                pictures[0]["label"] = "Simulation only · original portrait"
                return dict(deepcopy(self.data),images=pictures)
        if action == "offers":
            choices = [dict(code="fixture1", label="A40",gpu="NVIDIA A40",vram=48,hourly=.615,confirm="Rent A40",
                            stock="LOW",minutes=args["minutes"],site="CA-MTL-1"),
                       dict(code="fixture2",label="A100",gpu="NVIDIA A100 80GB PCIe",vram=80,hourly=2.115,
                            confirm="Rent A100",stock="HIGH",minutes=args["minutes"],site="CA-MTL-3")]
            return dict(deepcopy(self.data),offers=choices[1:] if self.fallback else choices)
        if action == "rent":
            assert args == dict(ticket="fixture2" if self.fallback else "fixture1",
                                confirm="Rent A100" if self.fallback else "Rent A40",minutes=120)
            model, site, rate, limit = (("A100 80 GB", "CA-MTL-3", 2.115, 120) if self.fallback else
                                        ("A40 48 GB", "CA-MTL-1", .615, 120))
            p.update(eligible=False, session="simulated", name="orla-demo", state="RUNNING",
                     setup="Waiting for SSH", pod="test", ssh=False)
            p["ledger"]["open"] = [dict(job="Orla notebook", gpu=model, session="drive/pods/simulated",
                region=site, state="RUNNING", checked=stamp(), stopAt=stamp(limit), estimate=.031,
                hourly=rate, notebook=True, expired=False, live=False, ageSeconds=0, warning="")]
            return dict(deepcopy(self.data), message="Rental verified. Waiting for the direct connection.")
        if action == "status":
            p.update(ssh=True, setup="Not installed")
        elif action == "install":
            p.update(setup="Installing", started=stamp(-2))
            return dict(deepcopy(self.data), message="Installing ComfyUI and verified base weights. No images sent.")
        elif action == "progress":
            if self.fallback:
                p.update(setup="Failed")
                return dict(deepcopy(self.data), message="Failed · Check the pod log. No retries.")
            self.ready_steps += 1
            if self.ready_steps == 1:
                return dict(deepcopy(self.data), message="Installing H3 · 2 of 3 model files verified.")
            p.update(setup="Ready")
            return dict(deepcopy(self.data), message="Ready to collect." if p["active"] else "Ready to render.")
        elif action == "render":
            assert args == dict(job=self.job, confirm=self.plan["graph"], session="simulated")
            p.update(active=dict(job=self.job, phase="render", when=stamp(-1)))
            self.data["takes"][0]["step"] = 3
            return dict(deepcopy(self.data), message="Submitted once.")
        elif action == "measure":
            assert args == dict(job=self.detail_job, session="simulated", inspected="test-photo",
                                confirm="test-photo", offsets=True, detail=True)
            p.update(active=dict(job=self.detail_job, phase="measure", when=stamp(-1)))
            self.data["takes"][1]["step"] = 1
            return dict(deepcopy(self.data), message="Simulated measurements submitted.")
        elif action == "collect":
            maps = p["active"]["phase"] == "measure"
            p.update(active=None)
            if maps:
                self.data["takes"][1]["step"] = 0
            else:
                self.data["takes"][0]["step"] = 2
                self.data["takes"].append(dict(job=self.detail_job,label="Front",view="front",resolution="detail",step=2))
            return dict(deepcopy(self.data), job=self.detail_job if maps else self.job,
                        message="Simulated maps saved." if maps else "Photo and graph verified and saved.")
        elif action == "review":
            if args["job"] in (self.job, self.detail_job):
                # Exercise a separate, simulated 47.6 MP front return. Do not copy
                # private example pixels or create a reviewable take in its name.
                detail = args["job"] == self.detail_job
                mapped = self.data["takes"][int(detail)]["step"] == 0
                row = dict(job=args["job"], key="ticket", view="front",
                           size=[5632,8448] if detail else [1664,2496], sha="test-photo", example=False,
                           mapped=mapped, warning=None, links={}, missed=[], prompt="Simulation only")
                if mapped:
                    row["offsets"] = dict(single=dict(count=100, median=12.), four=dict(count=100,median=3.))
                return dict(deepcopy(self.data), review=row, images=[])
            row = self.local(root, "review", job="feather48")
            return dict(deepcopy(self.data), review=row["review"], images=row["images"])
        elif action == "select":
            assert args["job"] == self.detail_job and len(args["checks"]) == 5 and args["note"]
            self.data["kept"] = {"front":self.detail_job}
            return dict(deepcopy(self.data), message="Kept Front for this reference set. The sculpt is still unlocked.")
        elif action == "hollow":
            assert args == dict(job=self.detail_job)
            return dict(deepcopy(self.data),links={"Compare face":"http://127.0.0.1:5204/sculpt/"},message="Simulation complete.")
        elif action == "prepare":
            assert args["view"] == "left45" and self.data["kept"]["front"] == self.detail_job
            plan = deepcopy(self.plan)
            plan["job"] = "drive_left45_0123456701234567"
            plan["options"] = args
            plan["study"].update(angle=[45, 0], prompt="Simulation only")
            self.data["takes"].append(dict(job=plan["job"], label="Left 45°", view="left45",
                                           resolution=args["resolution"], step=4))
            return dict(deepcopy(self.data), plan=plan, images=[])
        elif action == "delete":
            assert args == dict(confirm="orla-demo", discard=False, session="simulated")
            p.update(session=None, name=None, active=None, state="Closed", setup="Idle", eligible=True)
            p.pop("pod")
            p["ledger"]["open"] = []
            self.fallback = True
            return dict(deepcopy(self.data), message="Deletion verified.")
        elif action in ("live", "open"):
            return deepcopy(self.data)
        else:
            raise AssertionError("Unexpected action")
        return deepcopy(self.data)


def stamp(minutes=0):
    return (datetime.now(timezone.utc) + timedelta(minutes=minutes)).isoformat()


def simulate(studio):
    assert studio.offline
    studio.camera.value = "front"
    studio.buttons["restore"].click()
    fixture = SimulatedClient(studio)

    def advance(key):
        assert studio.next_action == key and not studio.go.disabled, (key, studio.next_action)
        studio.go.click()
        assert "Operation interrupted" not in studio.notice.value, key

    advance("quote")
    studio.confirm.value = "Rent A40"
    assert not studio.buttons["start"].disabled
    studio.resolution.value = "reference"
    assert studio.buttons["start"].disabled and studio.offer is None and not studio.confirm.value
    studio.resolution.value = "draft"
    studio.show_plan(dict(plan=fixture.plan, images=[]))
    studio.enable()
    advance("quote")
    studio.confirm.value = "Rent A40"
    studio.cancel.click()
    assert not studio.offer and not studio.confirm.value and studio.buttons["start"].disabled
    advance("quote")
    studio.confirm.value = "Rent A40"
    advance("start")
    studio.buttons["start"].click()
    advance("status")
    advance("install")
    advance("progress")
    advance("progress")
    assert studio.buttons["render"].disabled and not studio.consent.disabled
    studio.consent.value = True
    advance("render")
    studio.buttons["render"].click()
    studio.owner.value = "orla-demo"
    assert studio.buttons["delete"].disabled
    studio.mode = "review"
    studio.enable()
    assert studio.go.description == "Check render"
    advance("progress")
    assert studio.go.description == "Collect photo"
    advance("collect")
    assert studio.saved.value == fixture.job and studio.mode == "review"
    advance("review")
    assert studio.next_action == "measure"
    assert studio.offsets.layout.display == "none"
    studio.saved.value = fixture.detail_job
    advance("review")
    assert studio.offsets.layout.display != "none" and not studio.offsets.value
    studio.measure_consent.value = True
    studio.offsets.value = True
    assert not studio.measure_consent.value and "193 MiB" in studio.measure_hint.value
    studio.detail.value = False
    assert not studio.offsets.value and studio.offsets.layout.display == "none"
    studio.detail.value = studio.offsets.value = True
    studio.measure_consent.value = True
    advance("measure")
    advance("progress")
    advance("collect")
    advance("review")
    assert studio.next_action == "select" and "Four offsets 3.00" in studio.result.value
    for box in studio.checks.values():
        box.value = True
    studio.reason.value = "Simulation only"
    advance("select")
    assert studio.mode == "finish" and not studio.buttons["hollow"].disabled
    assert "Kept Front" in studio.quality_note.value
    studio.buttons["hollow"].click()
    assert "Compare face" in studio.hollow_links.value
    studio.links["end"].click()
    studio.owner.value = "orla-demo"
    advance("delete")
    assert studio.buttons["delete"].disabled and "Deletion verified" in studio.finish_note.value
    assert [action for action, _ in fixture.calls] == [
        "offers", "offers", "offers", "rent", "status", "install", "progress", "progress",
        "render", "progress", "collect", "review", "review", "measure", "progress", "collect", "review",
        "select", "hollow", "delete"]
    assert studio.kept.get("front") == fixture.detail_job
    advance("prepare")
    assert "Simulation only" in studio.transfer.value
    advance("quote")
    assert studio.go.description == "Rent A100"
    assert "CA-MTL-3" in studio.quote.value and "120 min" in studio.quote.value
    studio.confirm.value = "Rent A40"
    advance("start")
    assert fixture.calls[-1][0] == "offers" and "Type Rent A100" in studio.notice.value
    studio.confirm.value = "Rent A100"
    advance("start")
    advance("status")
    advance("install")
    advance("progress")
    assert "H3 installation failed" in studio.cue.value
    advance("end")
    studio.owner.value = "orla-demo"
    advance("delete")
    assert studio.pod["state"] == "Closed"
