"""One front per job, before accepting any remote model outputs."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, 'path', [str(ROOT/'proof/83-body'), *sys.path]):
    import h3_front_sensor as sensor
    import h3_front_memory as memory
    import h3_front_large as large
    import h3_session as control
    import pod_spend as costs


class FrontJob(unittest.TestCase):
    def test_control_rejects_bad_background_as_well_as_bad_foreground(self):
        import numpy as np
        ref=np.full((30,30),2.)
        ref[:4,:]=-30.
        bad=ref.copy()
        bad[:4,:]+=.00014
        audit=large.audit(bad,ref)
        self.assertEqual(audit['plausible99'],0)
        self.assertFalse(large.confirmed(audit))
        self.assertTrue(large.confirmed(large.audit(ref,ref)))
        prior=dict(items={},failed={'pointmap_full3072':'Not attempted after failed streaming control'},
                   controlError="Streaming check failed")
        self.assertEqual(large.pending(prior),['pointmap_full3072'])
        prior['items']['pointmap_full3072']={}
        with self.assertRaises(ValueError):
            large.pending(prior)

    def test_explicit_correction_only_for_failed_highest_resolution(self):
        record=dict(items={},failed={"normal_full4096":"CUDA out of memory"})
        self.assertEqual(memory.schedule(record),["normal_full4096"])
        for key in ("normal_full1024","typo","normal_full3072"):
            with self.assertRaises(ValueError):
                memory.schedule(dict(record,failed={key:"CUDA out of memory"}))
        with self.assertRaises(ValueError):
            memory.schedule(dict(record,items={"normal_full4096":{}}))
        with self.assertRaises(ValueError):
            memory.schedule(dict(record,failed={"normal_full4096":"shape mismatch"}))
        message="addmm: mat1 and mat2 shapes cannot be multiplied (1x13824 and 6144x512)"
        self.assertEqual(memory.schedule(dict(record,failed={"pointmap_full1536":message})),
                         ["pointmap_full1536"])
        for key in ("normal_full2048","pointmap_full1024"):
            with self.assertRaises(ValueError):
                memory.schedule(dict(record,failed={key:message}))

    def test_schedule_and_shapes(self):
        self.assertEqual(sensor.versions()['h3-turn-models.json'], sensor.MODELS)
        items = dict(sensor.expected())
        self.assertEqual(len(items), 26)
        self.assertEqual(items['pointmap_full1024'], [1023,682])
        for h in sensor.SIZES:
            shape = items["normal_full"+str(h)]
            self.assertEqual(shape, items["normal_full"+str(h)+"flip"])
            self.assertEqual(shape[:2], items["pointmap_full"+str(h)])
            self.assertEqual(shape[0]*2, shape[1]*3)
            self.assertLessEqual(shape[0],h)
        self.assertEqual(items["normal_shift0"],items["normal_shift2"])

    def test_only_the_selected_front(self):
        with patch.object(control,"ROOT",control.FRONT), patch.object(control,"verify") as check:
            for a,n in [('upload',[]),('submit',[]),('geometry',['another']),('anchors',[]),('solver',[])]:
                with self.assertRaises(ValueError):
                    control.connect(a,n)
            check.assert_not_called()
            start = datetime.now(timezone.utc)
            self.assertEqual(control.lease(start,start)-start,timedelta(hours=2))
            self.assertEqual(control.lease(start,start+timedelta(days=1))-start,timedelta(minutes=140))
            self.assertGreater(control.remaining_deadline(start,.62),control.lease(start,start+timedelta(days=1)))

    def test_front_cannot_add_to_the_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            for path in ["orbit","front-fields"]:
                root=Path(tmp)/path
                root.mkdir()
                receipt=dict(name=path,id="key",status="RUNNING",cost=.59,dataCenterId="CA-MTL-1",
                    createdAt="2026-12-22T01:00Z",stopAt="2026-12-22T03:00Z",checked="2026-12-22T02:00Z")
                for f in ("pod","requested","billing"):
                    sensor.write(root/(f+".json"),receipt)
            data=costs.estimate(Path(tmp))
            self.assertEqual(data["capUSD"],10)
            self.assertEqual(data["throughStopsUSD"],2.46)
            self.assertEqual(data["remainingUSD"],8.77)
            self.assertFalse(data["verifiedClosed"])
