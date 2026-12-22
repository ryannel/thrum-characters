"""Camera and sign checks for the covered Orla front. Synthetic controls only."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from tests.body_imports import study_imports

with study_imports():
    import h3_relief_check as probe


class FrontProbes(unittest.TestCase):
    def test_height_ignores_curvature_but_records_inset_with_negative_sign(self):
        y,x=np.mgrid[-32:33,-32:33]
        z=.09+.0001*x**2+1.e-5*x*y-.002*y+.00004*y**2
        np.testing.assert_allclose(probe.spot_signal(z)[6:-6,6:-6],0,atol=1.e-8)
        z[32,32]-=8.e-6
        mask=np.zeros(z.shape,bool)
        mask[32,32]=True
        score=probe.compare_spots(probe.spot_signal(z),mask)
        self.assertEqual(score["centre"]["median"],-6.)
        self.assertEqual(score["centre"]["negative"],1)
        self.assertEqual(score["nearby"]["absolute"],0.)
        mask[10,12]=True
        with self.assertRaisesRegex(ValueError,"offsets"):
            probe.compare_spots(probe.spot_signal(z),mask)

    def test_eyelids_use_native_coordinates_and_direction(self):
        y=np.arange(128,dtype="f")[:,None]+800
        a=np.deg2rad(y-850)
        normal=np.broadcast_to(np.stack([np.zeros_like(a),np.sin(a),np.cos(a)],axis=-1),(128,512,3)).copy()
        box=(2550,800,3062,928)
        control=normal.copy()
        control[:,:,1]*=-1
        for row in probe.eyelids(normal,box,control).values():
            self.assertAlmostEqual(row["degrees"],12.,places=3)
            self.assertAlmostEqual(row["control"],12.,places=3)
            self.assertLess(row["cosine"],-.7)

    def test_rays_that_miss_stay_in_the_denominator(self):
        z=np.array([[0.,.002,.021],[.005,.014,0.]])
        valid=np.array([[True,True,True],[True,False,True]])
        def render(*_):
            return np.array([[0,1,1],[0,2,-1]]),None,z
        view=SimpleNamespace(z=np.zeros_like(z),valid=valid,render=render)
        row=probe.compare_height(view,SimpleNamespace(xyz=None,faces=None),z)
        self.assertEqual((row["valid"],row["missing"]),(5,1))
        self.assertEqual(row["original"]["within1"],1)
        self.assertEqual(row["original"]["within5"],3)
        self.assertEqual(row["original"]["within20"],3)
        self.assertEqual(row["offset"]["within1"],4)

    def test_probe_publish_requires_matching_mesh_and_counts(self):
        item=dict(build="build",mesh="mesh",spots=dict(centre=dict(n=2)),
                  height=dict(original=dict(within1=10)))
        result=dict(report="parent",image="image",methods=dict(example=item),selectedXY=[[3,4],[12,7]])
        book=dict(front=dict(choice="example",order=["example"],methods=dict(example=dict(build="build",depth=[10])),
                             wider=dict(example=dict(mesh="mesh"))))
        pin=dict(report="parent",input="image",run="example",archive="archive")
        with patch.object(probe,"sealed",return_value="new"),patch.object(probe,"Cache"):
            self.assertEqual(probe.publish(pin,book,result)["report"],"new")
            self.assertNotIn("relief",book["front"])
            for edit in (dict(build="different"),dict(mesh="other"),dict(spots=dict(centre=dict(n=1))),
                         dict(height=dict(original=dict(within1=9)))):
                with self.assertRaisesRegex(ValueError,"export"):
                    probe.publish(pin,book,dict(result,methods=dict(example=dict(item,**edit))))
