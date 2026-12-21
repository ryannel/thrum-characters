"""Synthetic, offline checks for the private photographic workflow."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

WORKERS = Path(__file__).resolve().parents[1] / "proof/83-body"
with patch.object(sys, "path", [str(WORKERS), *sys.path]):
    import h3_colour
    import h3_panels
    import h3_session
    import pod_spend


class Coverage(unittest.TestCase):
    def test_control_only_changes_the_disk(self):
        source = Image.new("RGB",(150,200),(210,143,120))
        y,x = np.indices((200,150))
        mask=(x-75)**2+(y-106)**2<7.5**2
        edited=np.asarray(h3_colour.spot(source))
        self.assertTrue(np.array_equal(np.any(edited!=np.asarray(source),axis=2),mask))
        self.assertTrue(np.all(edited[mask,2]>edited[mask,0]))
        self.assertEqual(source.getpixel((75,106)),(210,143,120))

    def test_native_panels_exclude_no_pixels(self):
        tile=np.full((99,130,3),255,np.uint8)
        tile[12:80,10:55]=[125,90,35]
        tile[10:93,75:124]=[160,90,62]
        im=Image.fromarray(tile)
        parts=[]
        for box in h3_panels.bounds(im,["left","right"]):
            image,(x,y)=h3_panels.extract(im,box)
            self.assertEqual(image.width*3,image.height*2)
            parts.append(np.asarray(image)[y:y+box[3],x:x+box[2]-box[0]])
        self.assertTrue(np.array_equal(np.concatenate(parts,axis=1),tile))
        with self.assertRaises(ValueError):
            h3_panels.bounds(Image.new("RGB",im.size,"black"),["left","right"])


class Expenses(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base=Path(temp.name)
        self.root=self.base/"turn"
        self.root.mkdir()
        self.start=datetime(2026,12,21,10,tzinfo=timezone.utc)
        self.now=self.start+timedelta(hours=1)
        self.remote=dict(id="p",name="rental",cost=.59,createdAt=self.start.isoformat(),
            stopAt=(self.start+timedelta(hours=2)).isoformat(),dataCenterId=h3_session.DC,
            gpu=dict(id=h3_session.GPU,count=1),cloud="SECURE",status="RUNNING")
        for name in ["pod","requested"]:
            self.save(name,dict(id="p",name="rental",requested=self.start.isoformat()))

    def save(self,name,record):
        (self.root/(name+".json")).write_text(json.dumps(record))

    def test_one_hour_includes_disk_and_requires_deletion(self):
        self.save("billing",dict(self.remote,checked=self.now.isoformat()))
        totals=pod_spend.estimate(self.base)
        self.assertFalse(totals["verifiedClosed"])
        self.assertEqual(totals["estimateUSD"],.615)
        self.assertEqual(totals["throughStopsUSD"],1.23)
        self.save("deleted",dict(id="different",verified=self.now.isoformat()))
        with self.assertRaises(ValueError):
            pod_spend.estimate(self.base)
        self.save("deleted",dict(id="p",verified=self.now.isoformat()))
        totals=pod_spend.estimate(self.base)
        self.assertTrue(totals["verifiedClosed"])
        self.assertEqual(totals["throughStopsUSD"],.615)

    def test_read_only_then_bounded_renewal(self):
        calls=[]
        def fake(verb,path,data=None):
            calls.append(verb)
            self.remote.update(data or {})
            return self.remote.copy()
        with patch.object(h3_session,"ROOT",self.root), patch.object(h3_session,"api",fake), \
                patch.object(h3_session,"now",lambda:self.now),patch("builtins.print"):
            h3_session.verify()
            self.assertEqual(calls,["GET"])
            h3_session.verify(active=True)
            self.assertEqual(calls,["GET","GET","PATCH","GET"])
            self.now+=timedelta(hours=1)
            h3_session.verify(active=True,renew=True)
            self.assertEqual(self.remote["stopAt"],(self.start+timedelta(minutes=225)).isoformat())
            self.remote["id"]="wrong"
            with self.assertRaises(RuntimeError):
                h3_session.verify(active=True)
            self.assertEqual(len((self.root/"leases.jsonl").read_text().splitlines()),3)
            self.assertFalse((self.root/"billing.tmp").exists())
