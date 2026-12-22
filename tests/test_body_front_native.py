"""One-camera budget, provider parity and native graph probes. No model downloads."""
import sys
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
with patch.object(sys,"path",[str(ROOT/"proof/83-body"),*sys.path]):
    import h3_front_native as worker
    import h3_native_padding as restore
    import h3_native_windows as windows
    import h3_native_phases as sweep
    import h3_window_phases as more
    import h3_session as control
    import pod_spend as costs


class Native(unittest.TestCase):
    def test_registered_crops_and_offsets(self):
        windows_plan=windows.planned()
        self.assertEqual(len(windows_plan),45)
        self.assertEqual(len(sweep.planned()),8)
        self.assertEqual(len(more.planned()),20)
        self.assertFalse(set(sweep.planned())&set(worker.planned()))
        for key,row in sweep.planned().items():
            earlier=worker.planned()[key[:-2]+"00"]
            self.assertEqual(row["task"],"pointmap")
            self.assertIn(row["shift"],([1,0],[3,0]))
            self.assertEqual(dict(row,shift=[0,0]),earlier)
        for key,row in more.planned().items():
            earlier=windows_plan[key[:-1]]
            self.assertIn(row["shift"],(1,3))
            self.assertEqual(dict(row,shift=0),earlier)
        for part,box in windows.BOXES.items():
            a,b,c,d=box
            x,y,r,t=windows.expand(box)
            self.assertEqual(4*(r-x),5*(c-a))
            self.assertEqual(4*(t-y),5*(d-b))
            self.assertTrue(0<=x<=a<c<=r<=windows.SIZE[0])
            self.assertTrue(0<=y<=b<d<=t<=windows.SIZE[1])
            self.assertEqual([x,y,r,t],windows_plan[part+"_context"]["box"])
        with patch.object(control,"ROOT",control.NATIVE),patch.object(control,"verify") as verify:
            for action in ["regions","tiles","relative","probe","controls"]:
                with self.assertRaises(ValueError):
                    control.connect(action,["other"])
                with self.assertRaises(ValueError):
                    control.connect(action,[],"prior")
            verify.assert_not_called()

    def test_only_the_failed_attempts_plus_matched_control(self):
        names=restore.KEYS
        jobs=worker.planned()
        rows={g:dict(items={},failed={},jobs=jobs,versions=worker.versions(),source=worker.PHOTO)
              for g in ("meta","hf")}
        rows["meta"]["failed"].update({k:"load: 'padding_size'" for k in names[:2]})
        rows["hf"]["failed"][names[2]]="No such file: pixels_normal.npy"
        self.assertEqual(restore.missing(rows),names)
        rows["hf"]["items"][names[2]]={}
        with self.assertRaises(ValueError):
            restore.missing(rows)
        hf=rows["hf"]
        control="hf_pointmap_2048_frame00"
        target="hf_pointmap_2048_frame20"
        hf["failed"][target]="CUDA out of memory"
        with self.assertRaises(ValueError):
            restore.memory(rows)
        hf["items"][control]={}
        self.assertEqual(restore.memory(rows),{"control_"+control:control,target:target})
        hf["items"][target]={}
        with self.assertRaises(ValueError):
            restore.memory(rows)

    def test_schedule(self):
        plan=worker.planned()
        self.assertEqual(len(plan),44)
        self.assertEqual(worker.FOLDER,control.NATIVE)
        self.assertNotEqual(control.NATIVE,control.FRONT)
        self.assertIn(worker.FOLDER.name,costs.SESSIONS)
        self.assertEqual(set(worker.configs()),{"meta","pointmap","normal","kijai","marigold","templates","comfy"})
        self.assertEqual(set(v["group"] for v in plan.values()),set(worker.GROUPS))
        for task in worker.HUMAN:
            a,b=(plan[k] for k in ("meta_"+task+"_0","hf_"+task+"_official"))
            self.assertEqual(dict(a,group="hf"),b)
        for k,r in plan.items():
            if r["group"]=="marigold":
                self.assertEqual(r["height"]%48,0)
                self.assertEqual(r["shift"],[0,0])

    def test_no_override_of_worker_or_source(self):
        with patch.object(control,"ROOT",control.NATIVE),patch.object(control,"verify") as verify:
            for action,items in [("submit",[]),("geometry",["extra"]),("upload",[]),("anchors",[])]:
                with self.assertRaises(ValueError):
                    control.connect(action,items)
            verify.assert_not_called()
            start=datetime.now(timezone.utc)
            self.assertEqual(control.lease(start,start)-start,timedelta(hours=2))
            self.assertEqual(control.lease(start,start+timedelta(days=1))-start,timedelta(minutes=140))
            self.assertGreater(control.remaining_deadline(start,.62),control.lease(start,start+timedelta(hours=1)))

    def test_normal_proxy_selects_normal_variant(self):
        nodes=[dict(type=t,widgets_values=v) for t,v in {
            "UNETLoader":["base","default"],"LoraLoaderModelOnly":["task",1],
            "VAELoader":["vae"],"ConditioningLoader":["cond"],
            "ModelSamplingAuraFlow":[1.73,"img_to_img_velocity"],
            "MarigoldV2PostProcess":["depth"]}.items()]
        w=["euler","0.5, 0","normals","base","task","vae","cond","img_to_img_velocity"]
        data=dict(nodes=[dict(id=24,widgets_values=w)],definitions=dict(subgraphs=[dict(nodes=nodes)]))
        self.assertEqual(worker.template(data,"normals")["prediction"],"normals")
        with self.assertRaises(ValueError):
            worker.template(data,"depth")
        w[1]="1, 0"
        with self.assertRaises(ValueError):
            worker.template(data,"normals")
