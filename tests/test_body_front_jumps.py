"""An unexplained painted step should trigger inspection. Real slopes are retained."""
import unittest
from types import SimpleNamespace
import numpy as np
from tests.body_imports import study_imports

with study_imports():
    import h3_front_jumps as jumps


class PaintedEdge(unittest.TestCase):
    def setUp(self):
        y,x=np.indices((138,171))
        self.mask=np.hypot(x-85.,y-69.)<28
        self.valid=np.ones_like(self.mask)
        self.v=SimpleNamespace(camera=SimpleNamespace(scale=1000.),valid=self.valid)
        self.n=np.ones((*self.valid.shape,3))*[-.3,-.17,1.]
        self.n/=np.linalg.norm(self.n,axis=2,keepdims=True)
        self.plane=(.3*x-.17*y)/1000.

    def test_inclined_plane_and_decoder_phase(self):
        for z in [self.plane,self.plane+np.sin(np.indices(self.valid.shape)[0]*np.pi/2)*.002]:
            report=jumps.inspect_patch(z,self.n,1000.,self.mask,self.valid)
            self.assertEqual(report["status"],"no coherent step")
            self.assertEqual(report["beyondMm"],[0,0])

    def test_detects_an_unsupported_step_of_either_sign(self):
        for amount in [.006,-.007]:
            z=self.plane+self.mask*amount
            report=jumps.inspect_patch(z,self.n,1000.,self.mask,self.valid)
            self.assertEqual(report["status"],"inspect")
            self.assertAlmostEqual(report["mm"][1],-1000*amount)
            # Restore the inclined plane exactly on this synthetic example.
            out=jumps.hypothesis(self.v,z,self.n,z,self.mask)
            np.testing.assert_allclose(out,self.plane,atol=1.e-10)
            np.testing.assert_array_equal(out[:20],z[:20])

    def test_silhouette_does_not_get_filled(self):
        self.v.valid[36,85]=False
        with self.assertRaises(ValueError):
            jumps.hypothesis(self.v,self.plane,self.n,self.plane,self.mask)
        with self.assertRaises(ValueError):
            jumps.excess(self.plane,self.n,1.,np.nonzero(self.mask),span=3)
