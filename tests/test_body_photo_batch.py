"""Scheduling and replay of the bounded single-image measurement batch."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from tests.body_imports import study_imports

with study_imports():
    import h3_tile_plan as tiles
    import h3_tile_worker as worker
    import h3_tile_job as job
    import h3_tile_audit as audit
    import h3_active
    import pod_spend


def windows():
    # A toy pose with all limbs at different horizontal positions.
    joints = [[.28+.01*i,.13+.009*i,1.] for i in range(63)]
    joints[:21] = [[.5+(-1)**i*(.1+.003*i),.08+i*.04,1.] for i in range(21)]
    boxes = dict(head=[2000,0,3536,2048],hand0=[300,2500,1452,4036],hand1=[3900,2500,5052,4036],
                 foot0=[3200,6400,4736,8448],foot1=[1200,6400,2736,8448])
    return tiles.windows(joints,boxes)


class Predictions(unittest.TestCase):
    def test_receipt_pins_worker_versions_and_schedule(self):
        pin = job.read(job.HERE/audit.PIN)
        self.assertEqual(pin["image"],tiles.PHOTO)
        self.assertEqual(pin["workers"],{k:job.sha(job.HERE/k) for k in job.CODE})
        self.assertEqual(job.sha(job.HERE/"h3-turn-models.json"),tiles.MODELS)
        plan = dict(windows=windows())
        for task in worker.TASKS:
            jobs = list(worker.schedule(plan,task))
            self.assertEqual(len(jobs),pin["runs"][task]["predictions"])
            self.assertEqual(sum(len(tiles.offsets(task,r)) for _,r,_ in jobs),pin["runs"][task]["count"])
        self.assertEqual(sorted(n for n,v in windows().items() if v["reserve"]),pin["reserved"])

    def test_rectangles_and_mirror_slots(self):
        spec = dict(windows=windows())
        for name,row,flip in worker.schedule(spec,"normal"):
            a,b,c,d = row["box"]
            self.assertTrue(0<=a<c<=tiles.SIZE[0] and 0<=b<d<=tiles.SIZE[1])
            self.assertEqual(4*(c-a),3*(d-b))
            self.assertEqual(name.endswith("_flip"),flip)
            if flip:
                self.assertEqual(row["level"],"part")
        self.assertFalse(any(flip for _,_,flip in worker.schedule(spec,"pointmap")))
        for row in windows().values():
            steps = tiles.offsets("pointmap",row)
            self.assertEqual(len(set(steps)),row["phases"])
            self.assertEqual(steps[:4],[(0,0),(1,0),(-1,0),(2,0)])
            self.assertTrue(all(y for x,y in steps[4:]))

    def test_rejects_bad_pose_and_wrong_batch(self):
        with self.assertRaises(ValueError):
            tiles.windows([[.3,.5,1.]]*62,{})
        with self.assertRaises(ValueError):
            tiles.windows([[1.2,.5,1.]]*63,{})
        with self.assertRaises(ValueError):
            tiles.offsets("pointmap",dict(phases=3))
        with patch("builtins.print"),self.assertRaises(ValueError):
            job.describe(dict(windows={},image=tiles.PHOTO))

    def test_offline_cannot_reach_provider_actions(self):
        self.assertIn(job.POD,job.control.MEASUREMENTS)
        self.assertIn(job.POD.name,h3_active.JOBS)
        self.assertIn(job.POD.name,pod_spend.SENSORS)
        for action in ("create","quote","recover","status","renew","setup","logs","run","fetch normal","terminate"):
            with patch.dict(os.environ,THRUM_OFFLINE="1"),patch("sys.argv",["study",*action.split()]),self.assertRaisesRegex(ValueError,"offline"):
                job.main()

    def test_verifies_origins_receipt_and_sample_bytes(self):
        with tempfile.TemporaryDirectory() as folder,patch.object(worker,"INPUT",(6,8)):
            home = Path(folder)
            spec = dict(windows=dict(head=dict(level="anchor",phases=16)))
            z = np.zeros((1,8,6,3),dtype="f")
            z[...,2] = 1.
            np.savez_compressed(home/"head.npz",field=z)
            shot = dict(flipped=False,file=worker.sha(home/"head.npz"),seconds=1.,input="a"*64,
                        offsets=[[2,0]],raw=[hashlib.sha256(z.tobytes()).hexdigest()])
            receipt = dict(plan=spec,task="normal",gpu="NVIDIA A40",torch="2.16.0+cu",
                           transformers="5.27.1",pillow="13.0.0",items=dict(head=shot))
            path = home/"measurements.json"
            path.write_text(json.dumps(receipt))
            self.assertEqual(worker.verify(home,spec,"normal"),receipt)
            for field,value in (("offsets",[[0,0]]),("file","1"*64),("raw",["2"*64]),("flipped",True)):
                altered = dict(receipt,items=dict(head=dict(shot,**{field:value})))
                path.write_text(json.dumps(altered))
                with self.assertRaises(ValueError):
                    worker.verify(home,spec,"normal")
