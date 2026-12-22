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
        if action == "quote":
            if self.fallback:
                return dict(deepcopy(self.data), quote=dict(code="fixture", hourly=2.115, cap=1.7,
                    label="A100", confirm="Rent A100", minutes=42, site="CA-MTL-3"))
            return dict(deepcopy(self.data), quote=dict(code="fixture", hourly=.615, cap=1.7))
        if action == "start":
            assert args == dict(ticket="fixture", confirm="Rent A100" if self.fallback else "Rent A40")
            model, site, rate, limit = (("A100 80 GB", "CA-MTL-3", 2.115, 42) if self.fallback else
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
        elif action == "collect":
            p.update(active=None)
            self.data["takes"][0]["step"] = 2
            return dict(deepcopy(self.data), job=self.job, message="Photo and graph verified and saved.")
        elif action == "review":
            row = self.local(root, "review", job="feather48")
            return dict(deepcopy(self.data), review=row["review"], images=row["images"])
        elif action == "delete":
            assert args == dict(confirm="orla-demo", discard=False, session="simulated")
            p.update(session=None, name=None, active=None, state="Closed", setup="Idle", eligible=True)
            p.pop("pod")
            p["ledger"]["open"] = []
            self.fallback = True
            self.data["takes"][0]["step"] = 4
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
    studio.links["end"].click()
    studio.owner.value = "orla-demo"
    advance("delete")
    assert studio.buttons["delete"].disabled and "Deletion verified" in studio.finish_note.value
    assert [action for action, _ in fixture.calls] == [
        "quote", "quote", "quote", "start", "status", "install", "progress", "progress",
        "render", "progress", "collect", "delete"]
    advance("quote")
    assert studio.go.description == "Rent A100"
    assert "CA-MTL-3" in studio.quote.value and "42 min" in studio.quote.value
    studio.confirm.value = "Rent A40"
    advance("start")
    assert fixture.calls[-1][0] == "quote" and "Type Rent A100" in studio.notice.value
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
