"""One source and one request. No model loads."""
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
with patch.object(sys,"path",[str(ROOT/"proof/83-body"),*sys.path]):
    import h3_front_response as job
    import h3_session as control
    import pod_spend as costs


class Response(unittest.TestCase):
    def test_registered_source_and_paired_decimation(self):
        plan=job.planned()
        self.assertEqual(len(plan),80)
        for part in job.PARTS:
            box=job.BOXES[part]
            for d in job.DIVISORS:
                row=plan[f"{part}_div{d}_normal_00"]
                self.assertEqual(row["box"],list(box))
                self.assertEqual(row["factor"],d)
                self.assertEqual((box[2]-box[0])%d,0)
                self.assertEqual((box[3]-box[1])%d,0)
            a,b,c,e=job.detail(box)
            self.assertEqual((c-a,e-b),(768,1024))
            self.assertEqual((a+c,b+e),(box[0]+box[2],box[1]+box[3]))
        for dx in range(4):
            for dy in range(4):
                row=plan[f"frame_base_pointmap_{dx}{dy}"]
                self.assertEqual(row["shift"],[dx,dy])
                self.assertIsNone(row["box"])

    def test_tint_changes_only_blue_at_fixed_luminance(self):
        rgb=np.full((1024,682,3),[.71,.56,.45],dtype="f")
        rgb[:20,:50]=[.12,.28,.97]
        rgb[50:60,:50]=[.74,.81,1.]
        rgb[66,:50]=[.02,.04,.08]
        out=job.probe(rgb,"tint")
        self.assertTrue(np.all(out[:20,:50,1]>rgb[:20,:50,1]))
        self.assertTrue(np.array_equal(out[70:],rgb[70:]))
        self.assertTrue(np.array_equal(out[:,51:],rgb[:,51:]))
        def y(v):
            p=np.where(v<=.04045,v/12.92,((v+.055)/1.055)**2.4)
            return p@[.2126,.7152,.0722]
        np.testing.assert_allclose(y(out),y(rgb),rtol=0,atol=5.e-7)

    def test_placebo_controls_same_support_and_centre(self):
        rgb=np.full((1024,682,3),[.71,.56,.45],dtype="f")
        hard,fade=[job.probe(rgb,k) for k in ("hard","fade")]
        x,y,r=map(int,job.DISK)
        np.testing.assert_array_equal(hard[y,x],fade[y,x])
        self.assertTrue(np.array_equal(hard!=rgb,fade!=rgb))
        self.assertGreater(fade[y,x+r-4,0],hard[y,x+r-4,0])
        rgb[y,x,2]=.87
        with self.assertRaises(ValueError):
            job.probe(rgb,"hard")

    def test_separate_meter_and_actions(self):
        self.assertEqual(control.RESPONSE,job.FOLDER)
        self.assertIn(job.FOLDER.name,costs.SENSORS)
        self.assertNotEqual(job.FOLDER,control.NATIVE)
        with patch.object(control,"ROOT",control.RESPONSE),patch.object(control,"verify") as verify:
            start=datetime.now(timezone.utc)
            self.assertEqual(control.lease(start,start)-start,timedelta(hours=2))
            self.assertLessEqual(control.lease(start,start+timedelta(days=1)),control.remaining_deadline(start,.62))
            for action,items in [("submit",[]),("geometry",["extra"]),("anchors",[]),("relative",[]),
                                 ("probeinstall",[]),("regions",[]),("upload",[])]:
                with self.assertRaises(ValueError):
                    control.connect(action,items)
            verify.assert_not_called()
            with patch.object(job,"remote") as remote:
                control.connect("geometry",[])
                remote.assert_called_once_with("geometry",job.FOLDER,verify.return_value)

    def test_no_additive_budget(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(control,"ROOT",Path(tmp)), \
                patch.object(control,"MEASUREMENTS",(Path(tmp),)),patch.object(control,"quote") as quote, \
                patch.object(control,"estimate",return_value=dict(verifiedClosed=True,capUSD=10.,remainingUSD=.9)):
            with self.assertRaises(RuntimeError):
                control.create()
            quote.assert_not_called()
