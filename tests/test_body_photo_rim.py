"""Synthetic narrow gap and plane controls for native outline fitting."""
import unittest

import numpy as np

from tests.test_body_front_transfer import fixture, review, transfer, face_geometry
from tests.body_imports import study_imports

with study_imports():
    import h3_photo_rim as rim
    import h3_rim_review as reports


class PhotoEdge(unittest.TestCase):
    def setUp(self):
        self.v=fixture()
        self.mesh=transfer.sheet(self.v,self.v.z)
        self.rgb=np.full((*self.v.z.shape,3),255,np.uint8)
        self.rgb[self.v.foreground]=[183,105,73]
        # Shift the observed edge inside each registered ray interval.
        self.rgb=self.rgb.repeat(4,axis=0).repeat(4,axis=1)
        self.rgb=np.roll(self.rgb,1,axis=1)

    def test_pigment_and_warm_colour_are_both_foreground(self):
        rgb=np.array([[184,152,134],[42,78,171],[170,164,92],[240,240,240]],dtype=np.uint8)
        self.assertEqual((rim.evidence(rgb)>0).tolist(),[True,True,False,False])

    def test_fitted_plane_keeps_gap_and_all_heights(self):
        v=self.v
        output,details=rim.trace(v,self.mesh,self.rgb)
        self.assertEqual(details["unbracketed"],0)
        self.assertEqual(review.check_projection(v,self.mesh,v.z),review.check_projection(v,output,v.z))
        self.assertTrue(np.array_equal(output.faces,self.mesh.faces))
        k=int(v.foreground.sum())
        self.assertTrue(np.array_equal(output.xyz[:k],self.mesh.xyz[:k]))
        self.assertFalse(np.array_equal(output.xyz[k:,:2],self.mesh.xyz[k:,:2]))
        self.assertTrue(np.allclose(face_geometry(output.xyz,output.faces)[0],v.normal[23,20],atol=5.e-5))
        before=reports.coverage(v,self.mesh,self.rgb)["total"]
        after=reports.coverage(v,output,self.rgb)["total"]
        self.assertEqual(before["total"],after["total"])
        self.assertLess(after["outside"]+after["missing"],before["outside"]+before["missing"])
        with self.assertRaisesRegex(ValueError,"half-pixel"):
            rim.trace(v,output,self.rgb)

    def test_unobserved_boundary_is_reported_and_bounded(self):
        _,ij,step=rim.crossings(self.v,self.mesh)
        for level,want in [(np.full_like(self.rgb,255),.08),(self.rgb*0+[180,90,30],.92)]:
            t,summary=rim.fractions(level.astype("uint8"),self.v.z.shape,ij,step)
            self.assertEqual(summary["unbracketed"],len(ij))
            self.assertEqual(summary["nearEnd"],len(ij))
            self.assertTrue(np.allclose(t,want))
        with self.assertRaises(ValueError):
            rim.fractions(self.rgb,self.v.z.shape,ij,step,margin=.5)
        with self.assertRaises(ValueError):
            rim.fractions(self.rgb,self.v.z.shape,ij,step*2)

    def test_reject_folded_fringe(self):
        q=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
        with self.assertRaisesRegex(ValueError,"Folded"):
            rim.solve_heights(q,np.array([[0,1,2]]),2,np.zeros((1,2)))
