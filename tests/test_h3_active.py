"""Notebook status, explicit device selection and spend caps without any real GPU."""
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tests.body_imports import study_imports

with study_imports():
    import h3_active
    import h3_drive_pod as studio
    import h3_session as control
    import pod_spend


def catalogue(*devices):
    gpus, sites=[], []
    for label in devices:
        gpu,site,limit=studio.OFFERS[label]
        gpus.append(dict(id=gpu,secure=True,price={"secure":limit}))
        sites.append(dict(id=site,podDiskPrice=dict(containerDiskPerGbMonth=.10),
                          gpuAvailability=[dict(id=gpu,availability="LOW")]))
    return gpus,sites


class StudioStatus(unittest.TestCase):
    def setUp(self):
        self.base=Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(studio.d,"HOME",self.base/"drive"))
        studio.d.HOME.mkdir()
        self.enterContext(patch.dict(os.environ,THRUM_OFFLINE="1"))
        self.call=self.enterContext(patch.object(studio.h3_pod,"api"))
        self.enterContext(patch.object(control,"api",self.call))
        self.now=datetime.now(timezone.utc)-timedelta(seconds=30)
        self.since=self.now.isoformat()
        self.expiry=(self.now+timedelta(minutes=20)).isoformat()

    def rental(self,folder="front-urgt",end=False):
        root=self.base/folder
        root.mkdir(parents=True)
        record=dict(name="orla-urgt-0123456789ab",gpu="NVIDIA H100 80GB HBM3",id="simulation")
        for file in ("requested","pod"):
            (root/(file+".json")).write_text(json.dumps(record))
        billing=dict(name=record["name"],status="RUNNING",createdAt=self.since,checked=self.since,
                     stopAt=self.expiry,dataCenterId="CA-MTL-1",cost=4.39)
        (root/"billing.json").write_text(json.dumps(billing))
        if end:
            (root/"deleted.json").write_text(json.dumps(dict(id="simulation",verified=self.since)))
        return root, dict(billing,id="simulation",gpu=dict(count=1,id=record["gpu"]),cloud="SECURE")

    def test_existing_h100_is_visible_read_only_and_has_a_timestamp(self):
        self.rental()
        view=h3_active.snapshot(self.base)
        first,=view["open"]
        self.assertIn("H100",first["gpu"])
        self.assertIn("URGT",first["job"])
        self.assertEqual(first["stopAt"],self.expiry)
        self.assertFalse(first["expired"] or first["live"] or first["notebook"])
        self.assertGreaterEqual(first["ageSeconds"],29)
        self.assertFalse(studio.snapshot()["eligible"])
        with self.assertRaisesRegex(ValueError,"online"):
            h3_active.snapshot(self.base,live=True)
        self.call.assert_not_called()

    def test_refresh_neither_changes_the_ledger_nor_renews_a_timer(self):
        root,remote=self.rental()
        original=(root/"billing.json").read_bytes()
        remote["env"]={"secret":"private string"}
        self.call.return_value=remote
        with patch.dict(os.environ,THRUM_OFFLINE=""):
            view=h3_active.snapshot(self.base,live=True)
        self.call.assert_called_once_with("GET","pods/simulation")
        first,=view["open"]
        self.assertTrue(first["live"])
        self.assertGreater(first["estimate"],0)
        self.assertEqual(round(first["estimate"],4),view["estimateUSD"])
        self.assertEqual(view["remainingUSD"],round(view["capUSD"]-first["estimate"],4))
        self.assertEqual(view["pods"][0]["estimate"],first["estimate"])
        self.assertEqual(original,(root/"billing.json").read_bytes())
        self.assertNotIn("private string",json.dumps(view))

    def test_unreachable_provider_retains_saved_status(self):
        self.rental()
        self.call.side_effect=RuntimeError("private response")
        with patch.dict(os.environ,THRUM_OFFLINE=""):
            view=h3_active.snapshot(self.base,live=True)
        self.assertFalse(view["open"][0]["live"])
        self.assertIn("last saved",view["open"][0]["warning"])
        self.assertNotIn("private response",json.dumps(view))
        self.assertFalse(view["verifiedClosed"])

    def test_end_rental_survives_missing_quote_but_checks_name_and_pending_work(self):
        root=self.base/"drive/pods/0123456789abcdef"
        root.mkdir(parents=True)
        pod=dict(id="demo",name="orla-drive-abcdef123456")
        for key in ("requested","pod"):
            (root/(key+".json")).write_text(json.dumps(pod))
        (root/"pending.json").write_text("{}")
        self.call.side_effect=[pod,{},None]
        with patch.dict(os.environ,THRUM_OFFLINE=""), patch("builtins.print"):
            for name, discard in (("elsewhere",True),(pod["name"],False)):
                with self.assertRaisesRegex(ValueError,"Confirm the pod name"):
                    studio.run("delete",session=root.name,confirm=name,discard=discard)
            self.call.assert_not_called()
            studio.run("delete",session=root.name,confirm=pod["name"],discard=True)
        self.assertEqual([x.args for x in self.call.call_args_list],
                         [("GET","pods/demo"),("DELETE","pods/demo"),("GET","pods/demo")])
        self.assertTrue((root/"deleted.json").is_file())

    def test_deleted_recent_session_is_history_even_when_not_last_in_the_list(self):
        self.rental(end=True)
        root,_=self.rental("front-panel",end=True)
        # Both have the same timestamp. A later one wins regardless of list order.
        path=self.base/"front-urgt/deleted.json"
        path.write_text(json.dumps(dict(id="simulation",verified=(self.now+timedelta(seconds=5)).isoformat())))
        result=h3_active.snapshot(self.base)
        self.assertEqual(result["latest"]["session"],"front-urgt")
        self.assertEqual(result["open"],[])
        self.call.assert_not_called()


class Quotes(unittest.TestCase):
    def offer(self, *devices, budget=1.834):
        with patch.object(control,"catalog",return_value=catalogue(*devices)),patch("builtins.print"):
            return studio.best_offer(dict(remainingUSD=budget))

    def test_cheapest_authorized_offer_and_boundaries(self):
        both=self.offer("A100","A40")
        self.assertEqual((both["label"],both["minutes"],both["confirm"]),("A40",120,"Rent A40"))
        fast=self.offer("A100")
        self.assertEqual((fast["label"],fast["site"],fast["minutes"],fast["confirm"]),
                         ("A100","CA-MTL-3",43,"Rent A100"))
        self.assertAlmostEqual(fast["hourly"],2.115)
        self.assertLess(fast["minutes"]*fast["hourly"]/60+control.RESERVE,fast["cap"])
        self.assertLess(self.offer("A40",budget=.95)["minutes"],120)
        for changes in (dict(minutes=120),dict(site="US-MD-1"),dict(confirm="Rent A40"),dict(cap=10)):
            with self.assertRaises(ValueError):
                studio.validate_offer(dict(fast,**changes))
        with self.assertRaisesRegex(ValueError,"No supported"):
            self.offer("A100",budget=.36)
        with self.assertRaisesRegex(ValueError,"No supported"):
            self.offer()

    def test_accepted_a100_stays_the_same_on_restart_and_renewal(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            data=self.offer("A100")
            (path/"accepted.json").write_text(json.dumps(data))
            (path/"requested.json").write_text(json.dumps(dict(gpu=data["gpu"],site=data["site"],
                                                              rate=data["rate"],allocationUSD=data["cap"])))
            start=control.now()
            original=control.ROOT,control.GPU,control.DC,control.LIMIT,control.FRONT_CAP
            with studio.registered(path):
                self.assertEqual(control.GPU,data["gpu"])
                self.assertEqual(control.DC,data["site"])
                stop=control.lease(start,start)
                self.assertEqual(stop,start+timedelta(minutes=43))
                self.assertEqual(stop,control.lease(start,stop))
                self.assertLess(stop,control.remaining_deadline(start,control.LIMIT))
            self.assertEqual(original,(control.ROOT,control.GPU,control.DC,control.LIMIT,control.FRONT_CAP))

    def test_user_has_to_confirm_the_new_price_and_device(self):
        with tempfile.TemporaryDirectory() as tmp:
            prior=dict(estimateUSD=8.166,remainingUSD=1.834)
            with patch.object(studio.d,"HOME",Path(tmp)),patch.object(studio,"balance",return_value=prior), \
                 patch.object(control,"catalog",return_value=catalogue("A100")),patch.object(control,"create") as create, \
                 patch("builtins.print"):
                offer=studio.placement("quote","","")["quote"]
                with self.assertRaisesRegex(ValueError,"Rent A100"):
                    studio.placement("start",offer["code"],"Rent A40")
                create.assert_not_called()
                studio.placement("start",offer["code"],offer["confirm"])
                create.assert_called_once_with(max_rate=2.09)

    def test_notebook_rental_and_reconnect_respect_original_expiry_and_quote(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"drive"
            path.mkdir()
            prior=dict(estimateUSD=8.166,remainingUSD=1.834,capUSD=10.,verifiedClosed=True)
            stamp=control.now()-timedelta(minutes=20)
            def keygen(command, **kwargs):
                Path(command[command.index("-f")+1]).with_suffix(".pub").write_text("simulated public key")
            provider={}
            def api(command, route, payload=None):
                if command=="POST":
                    self.assertEqual(route,"pods")
                    provider.update(payload, dataCenterId="CA-MTL-1",id="simulation",
                                    createdAt=stamp.isoformat(),cost=.59,status="RUNNING",ssh=dict(direct=True))
                    return {"id":"simulation"}
                self.assertEqual((command,route),("GET","pods/simulation"))
                return provider
            with patch.object(studio.d,"HOME",path),patch.object(studio,"balance",return_value=prior), \
                 patch.object(control,"catalog",return_value=catalogue("A40")), \
                 patch.object(control,"estimate",return_value=prior),patch.object(control.sp,"run",side_effect=keygen), \
                 patch.object(control,"api",side_effect=api),patch("builtins.print"):
                with patch.object(control,"now",return_value=stamp):
                    offer=studio.placement("quote","","")["quote"]
                    studio.placement("start",offer["code"],offer["confirm"])
                with studio.registered(studio.current()):
                    self.assertTrue(control.verify(active=True,single="submit"))
                    self.assertEqual(provider["stopAt"],(stamp+timedelta(minutes=120)).isoformat())
                    provider["cost"]=.60
                    with self.assertRaisesRegex(ValueError,"price"):
                        control.verify(active=True,single="geometry")
