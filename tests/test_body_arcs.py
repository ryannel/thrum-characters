"""Confirm sharpness on a colour crossing with depth and on the exported planes."""
import unittest

import numpy as np

from tests.body_imports import study_imports

with study_imports():
    import h3_arc_controls as controls
    import h3_arc_probe as probe
    from depth.integration import arcs


class Arcs(unittest.TestCase):
    def setUp(self):
        y,x = np.indices((141,141))
        self.radius = np.hypot(x-70,y-70)
        self.mark = self.radius<32
        self.valid = np.full_like(self.mark,True)
        self.normal = np.zeros((*x.shape,3))
        self.normal[:,:,2] = 1.

    def test_signed_oblique_directions_and_finite_support(self):
        outer = arcs.profiles(self.mark,self.valid)
        y,x = np.indices(self.mark.shape)
        direction = np.stack((x-70.,70.-y,self.radius),axis=-1)
        theta = outer.angles(direction/np.maximum(np.linalg.norm(direction,axis=-1,keepdims=True),1.))
        np.testing.assert_allclose(theta,45.,atol=.02)
        self.valid[55:86,106:112] = False
        restricted = arcs.profiles(self.mark,self.valid)
        self.assertLess(restricted.supported.sum(),outer.supported.sum())
        self.assertTrue(restricted.supported.any())

    def test_blind_to_a_confirmed_bend(self):
        rows = controls.planted()
        self.assertEqual(rows["clean"]["changed"],0)
        self.assertEqual(rows["confirmed"]["changed"],0)
        self.assertGreater(rows["added"]["before"][0],10.)
        self.assertLess(rows["added"]["after"][-1],1.e-4)

    def test_arc_needs_both_local_and_total_support(self):
        p = arcs.profiles(self.mark,self.valid)
        d = np.zeros(len(p.pixels))
        d[:23] = 9.
        self.assertFalse(arcs.seeds(p,d)[0].any())
        d[:] = 0.
        d[::5] = 8.
        self.assertGreaterEqual((d>5).sum(),24)
        self.assertFalse(arcs.seeds(p,d)[0].any())
        d[p.pixels[:,0]<53] = 8.
        seed,_ = arcs.seeds(p,d)
        self.assertTrue(seed.any())
        self.assertFalse(seed[p.pixels[:,0]>78].any())

    def test_disconnected_or_undersized_masks(self):
        mark = self.mark.copy()
        mark[1,3] = True
        for m in (mark,self.radius<7,self.valid,self.mark.astype("f")):
            with self.assertRaises(ValueError):
                arcs.profiles(m,self.valid)
        with self.assertRaises(ValueError):
            arcs.confidence(self.mark,self.valid,self.normal,[])
        with self.assertRaises(ValueError):
            arcs.confidence(self.mark,self.valid,self.normal,[self.normal[1:]])

    def test_native_plane_change_beyond_both_flanks(self):
        a = np.deg2rad([[0,1,1,1,11,11,11,12],[0,9,10,10,20,20,20,21]])
        raw = np.stack([np.sin(a),np.zeros_like(a),np.cos(a)],axis=-1)
        row = probe.contrast(raw)
        self.assertEqual((row["count"],row["large"],row["severe"]),(2,1,0))
        mark = self.radius<21
        with self.assertRaises(ValueError):
            probe.sample(mark,1.,~self.valid,(0,0))
