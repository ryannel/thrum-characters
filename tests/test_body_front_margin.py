"""Exercise the same one-sheet, five-window operations on small planes."""
from dataclasses import replace
import unittest

import numpy as np
from tests.body_imports import study_imports
from tests.test_body_front_transfer import fixture, review, transfer, face_geometry

with study_imports():
    import h3_front_margin as margin


class Registered(unittest.TestCase):
    def test_overlapping_windows_have_no_shared_foot(self):
        y,x=np.indices((120,80))
        a=(x>10)&(x<27)&(y>20)&(y<98)
        b=(x>45)&(x<68)&(y>20)&(y<98)
        boxes=dict(first=(0,0,3910,8448),second=(1460,0,5632,8448))
        _,owner=margin.grid_owners(a|b,boxes)
        self.assertTrue(np.all(owner[a]==1))
        self.assertTrue(np.all(owner[b]==2))
        self.assertTrue(np.all(owner[~(a|b)]==0))
        with self.assertRaisesRegex(ValueError,"Overlapping"):
            margin.grid_owners(a|b|(y==41),boxes)
        with self.assertRaises(ValueError):
            margin.grid_owners(a&b,boxes)

    def test_rebuild_rim_after_replacing_entire_plane(self):
        v=fixture()
        m=transfer.sheet(v,v.z)
        count=v.foreground.sum()
        delta=v.valid.astype("f")*0.
        delta[v.foreground]=.002
        h=v.z+delta
        xyz=m.xyz.copy()
        xyz[:count,2]=h[v.foreground]
        image=np.where(v.foreground[:,:,None],[224,171,130],[255,255,255]).astype("uint8")
        revised,stats=margin.new_contour(v,replace(m,xyz=xyz),h,image)
        self.assertEqual(stats["unbracketed"],0)
        review.check_projection(v,revised,h)
        self.assertTrue(np.allclose(face_geometry(revised.xyz,revised.faces)[0],v.normal[23,20],atol=4.e-5))

    def test_fine_vertices_retain_the_original_pitch_and_gap(self):
        v=fixture()
        m=transfer.sheet(v,v.z)
        limits,owner=margin.grid_owners(v.foreground,dict(whole=(0,0,5632,8448)))
        xyz,faces,xy=margin.tessellate(v,m,owner,limits)
        self.assertTrue(np.array_equal(xyz[:len(m.xyz)],m.xyz))
        self.assertGreater(len(faces),len(m.faces))
        self.assertTrue(np.array_equal(v.camera.project(xyz)[:,:2]*2,xy.T))
        fine=transfer.Surface(xyz,faces,np.zeros(len(xyz)))
        review.check_projection(v,fine,v.z)

    def test_unregistered_combination_is_rejected(self):
        with self.assertRaisesRegex(ValueError,"policy"):
            margin.refine(None,None,None,None,None,["hand0"])
