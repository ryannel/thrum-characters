"""A change in colour cannot overrule geometric measurements on its own."""
import unittest
import numpy as np

from tests.body_imports import study_imports
from tests.test_body_sensor import camera, plane

with study_imports():
    import h3_chord_fit as edge
    from depth.integration import chords


class Secants(unittest.TestCase):
    def setUp(self):
        self.y,self.x = np.indices((76,89))
        self.valid = np.ones_like(self.y,dtype=bool)
        self.n = chords.unit(np.array([.22,-.30,1.]))

    def test_plane_with_camera_tilt_and_parallel_limit(self):
        for k in (0.,.8,1.3):
            cam = camera(k)
            z = plane(cam,self.x,self.y,self.n)
            values,valid = chords.secants(cam,z,self.valid,3)
            np.testing.assert_allclose(values[valid],np.broadcast_to(self.n,values[valid].shape),atol=5.e-5)
            self.assertTrue(np.all(values[~valid]==0))

    def test_never_cross_a_gap_or_wrap(self):
        cam = camera()
        z = plane(cam,self.x,self.y,self.n)
        self.valid[:,46] = False
        z[~self.valid] = np.nan
        values,valid = chords.secants(cam,z,self.valid,4)
        excess,full = chords.unsupported(values,(values,),valid)
        self.assertFalse(full[20,53] or full[20,5] or full[20,-5])
        self.assertTrue(full[20,55])
        self.assertEqual(excess.max(),0.)
        with self.assertRaises(ValueError):
            chords.secants(cam,z,~self.valid,4)

    def test_one_corroborating_depth_protects_a_bend(self):
        flat = np.zeros(self.x.shape+(3,),float)
        flat[:,:,2] = 1.
        bent = flat.copy()
        bent[:,45:] = self.n
        for fields,expected in [([flat],True),([flat,bent],False),([bent,flat],False)]:
            extra,common = chords.unsupported(bent,fields,self.valid)
            self.assertEqual(extra[20,45]>5.,expected)
            self.assertTrue(common[20,45])
            self.assertEqual(extra[20,54],0.)

    def test_mask_is_not_evidence_and_a_tie_is_not_enough(self):
        mark = self.x<45
        xs = np.full(4,44)
        ys = np.array([14,30,46,62])
        for amount in (0,1,2,3,4):
            q = np.zeros_like(self.x,float)
            q[ys[:amount],44] = 10.
            q[:,55] = 90.
            reach,state = chords.selection(q,self.valid,mark,(xs,ys))
            self.assertEqual(state,dict(total=4,flagged=amount,active=amount>2))
            self.assertTrue((reach[ys[amount:],44]>3.).all())
        with self.assertRaises(ValueError):
            chords.selection(q,self.valid,mark,(xs,ys+100))

    def test_radial_component_can_change_independently(self):
        src = np.array([[.2,.3,1.],[.05,-.2,1.]])
        targets = chords.unit(np.array([[.11,.07,.8],[-.7,.1,.9]]))
        xy = np.array([[2.,0.],[0.,-1.]])
        out = chords.radial(src,targets,xy)
        np.testing.assert_allclose(np.linalg.norm(out,axis=1),1.)
        np.testing.assert_allclose(out[[0,1],[1,0]],chords.unit(src)[[0,1],[1,0]])
        np.testing.assert_allclose(out[[0,1],[0,1]]/out[:,2],targets[[0,1],[0,1]]/targets[:,2])
        with self.assertRaises(ValueError):
            chords.radial(src,targets,xy*0)

    def test_bounded_transition(self):
        np.testing.assert_allclose(edge.ramp(np.array([-1.,0.,.5,1.,2.])),[0.,0.,.5,1.,1.])
