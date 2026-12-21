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
    import h3
    import h3_quality
    import h3_turn
    import h3_probe
    import h3_panels
    import h3_session
    import pod_spend


class Audit(unittest.TestCase):
    def test_seed_controls_and_camera_cues(self):
        self.assertEqual(h3.job_seed(None), 12345)
        self.assertEqual(h3.job_seed({"seed":12346}), 12346)
        with self.assertRaises(ValueError):
            h3.job_seed({"seed":0})
        for key,(yaw,tilt) in h3_turn.VIEWS.items():
            if not yaw:
                continue
            prompt = h3_turn.turntable(key)
            self.assertIn(f"{abs(yaw)} degrees",prompt)
            self.assertIn("opaque blue",prompt)
            if tilt:
                self.assertIn("DOWN" if tilt > 0 else "UP",prompt)

    def test_graph_comparison_counts_each_intervention(self):
        from copy import deepcopy
        def node(kind,**values):
            return dict(class_type=kind,inputs=values)
        original={
            "out":node("SaveImage",images=["decode",0],filename_prefix="A"),
            "decode":node("VAEDecode",samples=["sample",0]),
            "sample":node("SamplerCustomAdvanced",guider=["g",0],latent_image=["c",1],
                          noise=["n",0],sampler=["s",0]),
            "g":node("BasicGuider",conditioning=["c",0]),
            "n":node("RandomNoise",noise_seed=12345),
            "s":node("KSamplerSelect",sampler_name="euler"),
            "c":node("C",width=5632,height=8448,prompt="A",**{"images.image_1":["in",0]}),
            "in":node("LoadImage",image="source.png"),
        }
        changed=deepcopy(original)
        changed["out"]["inputs"]["filename_prefix"]="B"
        self.assertEqual(h3_quality.compare(original,changed),[])
        for key,field,value,diff in [("s","sampler_name","lcm","sampler"),
                                    ("n","noise_seed",12346,"seed"),
                                    ("in","image","new.png","input"),
                                    ("c","height",4096,"canvas"),
                                    ("c","prompt","B","other")]:
            edit=deepcopy(changed)
            edit[key]["inputs"][field]=value
            self.assertEqual(h3_quality.compare(original,edit),[diff])
        edit["n"]["inputs"]["noise_seed"]=42
        self.assertEqual(h3_quality.compare(original,edit),["seed","other"])


class Coverage(unittest.TestCase):
    def test_equal_brightness_controls(self):
        image=Image.new("RGB",(300,400),(210,147,125))
        image.paste((20,40,185),(108,106,131,172))
        original=np.asarray(image)
        painted=h3_colour.pigment(original)
        blue=np.asarray(h3_colour.spot(image))
        disk=np.any(blue!=original,axis=2)
        self.assertFalse((disk&painted).any())
        for kind,changed,reference in (("grey",disk,blue),("bright",disk,original),
                                       ("neutral",painted,original)):
            controlled,error=h3_probe.control(image,kind)
            sample=np.asarray(controlled)
            self.assertLess(error,.005)
            self.assertTrue(np.array_equal(sample[~changed],original[~changed]))
            self.assertTrue(np.all(np.any(sample[changed]!=original[changed],axis=1)))
            difference=(h3_probe.decode(sample[changed])-h3_probe.decode(reference[changed]))@h3_probe.LUMA
            self.assertLess(float(np.max(abs(difference))),.005)
        self.assertTrue(np.array_equal(np.asarray(h3_probe.control(image,"repeat")[0]),original))

    def test_broad_filter_preserves_an_affine_plane_across_zero_thickness_mark(self):
        from types import SimpleNamespace
        y,x=np.indices((400,300),dtype="f")
        z=.001*x+.0005*y
        normal=np.broadcast_to(np.array([0,0,1.],dtype="f"),(*x.shape,3))
        view=SimpleNamespace(z=z,normal=normal,valid=np.ones_like(z,dtype=bool))
        rgb=np.full((*x.shape,3),170,np.uint8)
        rgb[140:240,100:200]=[15,55,176]
        changed,direction=h3_colour.broad(rgb,view)
        self.assertLess(float(np.max(abs(changed-z))),.0015)
        self.assertTrue(np.array_equal(direction,normal))
        self.assertTrue(np.array_equal(changed[:100],z[:100]))
        self.assertFalse(np.shares_memory(changed,z))

    def test_boundary_includes_blue_and_margin(self):
        rgb=np.full((1023,682,3),190,np.uint8)
        rgb[490:530,300:370]=[15,55,176]
        excluded=h3_colour.exclude(rgb)
        self.assertTrue(excluded[489:531,300:370].all())
        self.assertTrue(excluded[480,338])
        self.assertFalse(excluded[479,338])
        self.assertFalse(excluded[110,340])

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
