"""Controller boundaries for the fixed, one-shot source comparisons."""
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tests.body_imports import study_imports

with study_imports():
    import h3_source_lease as job
    import pod_spend as costs

control=job.control


def plan(worker):
    files=job.WORKERS[worker][1]
    return dict(job=worker.NAME,graph=worker.GRAPH,calls=1,retries=0,
                files={f:job.digest(job.worker_file(f)) for f in files if f!="h3_setup.py"},
                inputs=worker.INPUTS if worker in job.SIGNED else {},
                study=dict(anchor=job.rig.h3.DESIGN if worker in job.SIGNED else job.first.SOURCE,
                           guides=list(worker.GUIDES)))


class SourceLease(unittest.TestCase):
    def test_prompt_comparison_cannot_change_likeness_source_or_pose(self):
        baseline=job.TAKES["focus"]
        for take in job.PHRASES.values():
            spec=take.specification()
            self.assertEqual(take.INPUTS,baseline.INPUTS)
            self.assertEqual(dict(spec,prompt=baseline.PROMPT),baseline.specification())
            self.assertNotEqual(take.GRAPH,baseline.GRAPH)
            self.assertNotEqual(spec["prompt"],baseline.PROMPT)
            self.assertEqual(job.WORKERS[take][1][-1],"h3_studio.py")
            self.assertIn("opaque",spec["prompt"])
        text=job.TAKES["studio"].PROMPT
        self.assertIn("natural complexion, freckles and body proportions",text)
        self.assertIn("Flat, even and soft neutral lighting eliminates all shadows.",text)

    def test_extra_face_belongs_to_the_sheet_and_adds_one_slot(self):
        baseline=job.TAKES["axis"]
        trial=job.TAKES["focus"]
        self.assertEqual(trial.GUIDES,(*baseline.GUIDES,"detail.png"))
        spec=trial.specification()
        self.assertEqual(spec.pop("faceBox"),[259,50,515,306])
        self.assertEqual(len(spec.pop("facePixels")),64)
        self.assertEqual(spec["guides"].pop(),"detail.png")
        spec["prompt"]=spec["prompt"].replace(
            "<Picture 3> is a close-up of the same <Subject 1> from <Picture 1>. ","")
        self.assertEqual(spec,baseline.specification())
        self.assertEqual({k:trial.INPUTS[k] for k in baseline.GUIDES},baseline.INPUTS)
        self.assertEqual(job.WORKERS[trial][1][-1],"h3_focus.py")
        self.assertNotEqual(baseline.GRAPH,trial.GRAPH)

    def test_exposure_takes_keep_all_conditions_except_prompt(self):
        baseline=job.TAKES['bones']
        for worker in job.EXPOSURES.values():
            spec=worker.specification()
            self.assertNotEqual(spec['prompt'],baseline.PROMPT)
            self.assertEqual(dict(spec,prompt=baseline.PROMPT),baseline.specification())
            self.assertIn('opaque',worker.PROMPT)
            self.assertEqual(worker.INPUTS,baseline.INPUTS)
            self.assertNotEqual(worker.GRAPH,baseline.GRAPH)
            self.assertEqual(job.WORKERS[worker][1][-1],'h3_exposure.py')

    def test_only_confirmed_capacity_refusal_can_free_the_request_slot(self):
        req={"name":"orla-rig-0123456789ab"}
        reply=dict(status=400,detail="There are no longer any instances available with the requested specifications. Please refresh and try again.")
        with (tempfile.TemporaryDirectory() as tmp,patch.object(control,"ROOT",Path(tmp)),
              patch.object(control,"api",return_value=dict(pods=[req])) as records):
            path=Path(tmp)/"requested.json"
            control.write(path,req)
            for other in (dict(reply,status=500),dict(reply,detail="Timeout"),{},None):
                with self.assertRaises(ValueError):
                    control.reject_capacity(req,other)
            records.assert_not_called()
            with self.assertRaises(RuntimeError):
                control.reject_capacity(req,reply)
            self.assertTrue(path.exists())
            records.return_value=dict(pods=[])
            with patch.object(control,"read",return_value={"name":"another request"}):
                with self.assertRaises(ValueError):
                    control.reject_capacity(req,reply)
            self.assertTrue(path.exists())
            control.reject_capacity(req,reply)
            self.assertFalse(path.exists())
            self.assertEqual(control.read(Path(tmp)/"refused"/req["name"]/path.name),req)
            for call in records.call_args_list:
                self.assertEqual(call.args,("GET","pods"))

    def test_scoped_roots_and_nonadditive_clock(self):
        roots=[row[0] for row in job.WORKERS.values()]
        self.assertEqual(len(set(roots)),len(roots))
        self.assertEqual(roots,[control.RESPONSE,*control.ISOLATED])
        for root in roots[1:]:
            self.assertIn(root.name,costs.SENSORS)
            with patch.object(control,"ROOT",root),patch.object(control,"verify") as verify:
                start=datetime.now(timezone.utc)
                self.assertEqual(control.lease(start,start)-start,timedelta(hours=2))
                self.assertLessEqual(control.lease(start,start+timedelta(days=1)),
                                     control.remaining_deadline(start,.62))
                for action,items in [("submit",[]),("geometry",["extra"]),("setup",[]),
                                     ("anchors",[]),("renew",["extra"])]:
                    with self.assertRaises(ValueError):
                        control.connect(action,items)
                verify.assert_not_called()
                control.connect("renew",[])
                verify.assert_called_once_with(active=True,renew=True)

    def test_all_guards_precede_remote_access(self):
        for worker,(root,_) in job.WORKERS.items():
            with (patch.object(control,"ROOT",root),patch.object(control,"verify") as verify,
                  patch.dict(os.environ,{"THRUM_OFFLINE":"1"})):
                for action in ("setup","logs","submit","fetch"):
                    with self.assertRaises(ValueError):
                        job.run(action,worker)
                with patch.dict(os.environ,{"THRUM_OFFLINE":""}):
                    for other in job.WORKERS:
                        if other is not worker:
                            with self.assertRaises(ValueError):
                                job.run("logs",other)
                    with self.assertRaises(ValueError):
                        job.run("extra",worker)
                    for key,value in (("job","extra"),("calls",2),("retries",1),("graph","changed"),
                                      ("files",{}),("study",dict(anchor="extra",guides=[]))):
                        owner=type(worker) if worker in job.TAKES.values() else worker
                        with patch.object(owner,"plan",return_value=dict(plan(worker),**{key:value})):
                            with self.assertRaises(ValueError):
                                job.run("submit",worker)
                verify.assert_not_called()

    def test_one_upload_of_the_covered_front_and_no_replacement(self):
        for worker,(root,files) in job.WORKERS.items():
            if worker in job.SIGNED:
                continue
            with (tempfile.TemporaryDirectory() as tmp,patch.object(worker,"HOME",Path(tmp)),
                  patch.dict(os.environ,{"THRUM_OFFLINE":""}),patch.object(control,"ROOT",root),
                  patch.object(control,"verify") as verify,patch.object(job.sp,"run") as call,
                  patch.object(worker,"plan",side_effect=lambda:plan(worker)),
                  patch.object(job,"transport",return_value=(["ssh"],["scp"],"host"))):
                job.run("submit",worker)
                verify.assert_called_once_with(active=True)
                commands=[c.args[0] for c in call.call_args_list]
                self.assertIn(files[-1]+" --render",commands[-1][-1])
                self.assertIn("test ! -e run.log",commands[-1][-1])
                self.assertIn(job.first.SOURCE,commands[-1][-1])
                uploads=[c[1] for c in commands if c[0]=="scp"]
                self.assertEqual(uploads,[] if worker is job.first else [job.first.ORIGINAL/"image.png"])
                (Path(tmp)/worker.NAME).mkdir()
                with self.assertRaises(FileExistsError):
                    job.run("submit",worker)
                verify.assert_called_once()
                job.run("logs",worker)
                verify.assert_called_with(active=False)

    def test_rig_uses_only_the_pose_and_signed_sheet(self):
        for worker in job.SIGNED:
            with self.subTest(worker=worker.NAME):
                self.check_signed(worker)

    def check_signed(self,worker):
        files=[Path("private")/k for k in worker.GUIDES]
        owner=type(worker) if worker in job.TAKES.values() else worker
        hashes={**worker.INPUTS,**{job.worker_file(f).name:job.digest(job.worker_file(f))
                                   for f in job.WORKERS[worker][1]}}
        with (tempfile.TemporaryDirectory() as tmp,patch.object(owner,"HOME",Path(tmp)),
              patch.dict(os.environ,{"THRUM_OFFLINE":""}),patch.object(control,"ROOT",job.WORKERS[worker][0]),
              patch.object(control,"verify") as verify,patch.object(job.sp,"run") as call,
              patch.object(owner,"inputs",return_value=files),
              patch.object(job,"digest",side_effect=lambda f:hashes[f.name]),
              patch.object(owner,"plan",side_effect=lambda:plan(worker)),
              patch.object(job,"transport",return_value=(["ssh"],["scp"],"host"))):
            job.run("submit",worker)
            verify.assert_called_once_with(active=True)
            commands=[c.args[0] for c in call.call_args_list]
            self.assertEqual([c[1:-1] for c in commands if c[0]=="scp"],[files])
            self.assertNotIn(job.first.SOURCE,commands[-1][-1])
            for value in worker.INPUTS.values():
                self.assertIn(value,commands[-1][-1])
            for name in worker.GUIDES:
                hashes[name]='changed'
                call.reset_mock()
                with self.assertRaises(ValueError):
                    job.run("submit",worker)
                self.assertFalse(any(c.args[0][0]=="scp" for c in call.call_args_list))
                hashes[name]=worker.INPUTS[name]
