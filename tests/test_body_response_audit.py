"""Known signals in the decoder and across a pigment boundary."""
import unittest
from unittest.mock import patch
import numpy as np
from tests.body_imports import study_imports

with study_imports():
    import h3_response_audit as audit
    import h3_colour_audit as colour


class Sensors(unittest.TestCase):
    def test_alignment_retains_the_original_lattice(self):
        y,x=np.ogrid[:1024,:768]
        t=np.zeros((1024,768,3),np.float32)
        t[...,0]=x%2
        t[...,1]=y%2
        t[...,2]=x+y
        def read(part,variant,task,dx,dy):
            return np.roll(t,(dy,dx),axis=(0,1))
        with patch.object(audit,"array",side_effect=read):
            out=audit.frame("base",[(x,y) for x in range(4) for y in range(4)])
            np.testing.assert_array_equal(out[:-3],t[:-3,43:725])
            with self.assertRaises(ValueError):
                audit.frame("base",[(1,0),(1,0)])
            with self.assertRaises(ValueError):
                audit.frame("base",[(1,4)])

    def test_missing_support_cannot_make_a_good_crossing(self):
        blue=np.zeros((70,88),bool)
        blue[:,:48]=True
        valid=np.ones_like(blue)
        valid[20:40,55]=False
        idx=colour.chord_indices(blue,valid)
        self.assertEqual(idx[0].shape,(50,26))
        self.assertTrue(valid[idx].all())
        self.assertTrue(blue[idx][:,:13].all())
        self.assertFalse(blue[idx][:,13:].any())
        with self.assertRaises(ValueError):
            colour.chord_indices(blue,blue)
        with self.assertRaises(ValueError):
            colour.chord_indices(blue,valid,offset=4)

    def test_plane_does_not_create_a_ridge_but_a_fold_does(self):
        y,x=np.indices((80,80))
        blue=x>39
        z=.001*x+.002*y
        n=np.broadcast_to([0.,0.,1.],(*blue.shape,3)).copy()
        idx=colour.chord_indices(blue,np.ones_like(blue))
        first=colour.ridge(z,n,idx)
        self.assertEqual(first["absBowMm"]["medians"],[0.]*3)
        self.assertEqual(first["degrees"]["paired"],0.)
        n[blue]=[.5,0.,np.sqrt(.75)]
        second=colour.ridge(z-.001*np.maximum(0.,x-39.5),n,idx)
        self.assertAlmostEqual(second["degrees"]["paired"],30.)
        self.assertAlmostEqual(second["absBowMm"]["paired"],1.)
        reverse=colour.chord_indices(~blue,np.ones_like(blue))
        other=colour.ridge(z-.001*np.maximum(0.,x-39.5),n,reverse)
        self.assertEqual(other,second)
