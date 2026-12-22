"""Known samples on a plane, at its rim, and between two depth layers."""
from types import SimpleNamespace
import unittest

import numpy as np

from tests.body_imports import study_imports

with study_imports():
    import h3_front_footprint as f
    import h3_sampling_review as review
    from depth.camera import Camera


class FrontSampling(unittest.TestCase):
    def test_signed_error_bands_and_no_score_outside_measurements(self):
        z=np.array([[.021,-.021,.020,-.020,0.,np.nan]])
        degrees=np.array([[26.,25.,10.,5.,0.,np.nan]])
        depth,angle=review.display(np.isfinite(z),z,degrees)
        self.assertGreater(depth[0,0,0],depth[0,0,2])
        self.assertGreater(depth[0,1,2],depth[0,1,0])
        self.assertGreater(depth[0,0,0],depth[0,2,0])
        self.assertGreater(angle[0,0,0],angle[0,1,0])
        np.testing.assert_array_equal(angle[0,3],angle[0,4])
        self.assertFalse(angle[0,5].any() or depth[0,5].any())

    def test_slope_keeps_its_pixel_centres(self):
        c=Camera(np.eye(3),100,np.array([2.4,1.3,1.2]))
        xy=np.array([[-1,-1],[7,-1],[7,4],[-1,4]])
        xyz=c.unproject(np.c_[xy,.5+.02*xy[:,0]+.03*xy[:,1]])
        m=SimpleNamespace(xyz=xyz,faces=np.array([[0,1,2],[0,2,3]],np.int32))
        u=np.array([[.2,-.3,1.]]*2)
        u/=np.linalg.norm(u,axis=1,keepdims=True)
        for k in (1,2,4):
            support,z,n=f.observe(c,(4,7),m,u,k)
            self.assertTrue(support.all())
            y,x=np.indices((4,7))
            np.testing.assert_allclose(z,.5+.02*x+.03*y,atol=2e-7)
            np.testing.assert_allclose(n,np.broadcast_to(u[0],n.shape),atol=2e-7)

    def test_covered_samples_only(self):
        hit=np.array([[0,-1,-1,-1],[-1,1,-1,-1]])
        z=np.where(hit==0,.6,np.where(hit==1,.2,np.nan))
        axes=np.array([[1.,0.,0.],[0.,0.,1.]])
        valid,mean,normal=f.accumulate(hit,z,axes,2)
        np.testing.assert_array_equal(valid,[[True,False]])
        np.testing.assert_allclose(mean,[[.4,0.]])
        np.testing.assert_allclose(normal[0,0],[2**-.5,0.,2**-.5])
        with self.assertRaises(ValueError):
            f.accumulate(hit,z,axes,3)
        with self.assertRaises(ValueError):
            f.accumulate(hit-1,z,axes,2)
        with self.assertRaises(ValueError):
            f.accumulate(hit,z*np.nan,axes,2)

    def test_known_step_produces_two_large_residuals_per_row(self):
        # No model or fitting errors. Truth at x=3 and 4 is separated by
        # 12 cm. Bilinear registration moves each of those rays by 3 cm.
        z=np.array([[.0,.0,.12,.12]]*2)
        n=np.zeros(z.shape+(3,))
        n[:,:,2]=1.
        hi=z.repeat(2,0).repeat(2,1)
        support,obs,normals=f.reconstruct(z,n,np.ones_like(z,bool),hi.shape)
        self.assertTrue(support.all())
        result=f.numbers(obs,normals,hi,normals,support,support)
        self.assertEqual((result["n"],result["mm20"],result["deg25"]),(32,8,0))
        self.assertEqual(result["mm"],[0.,30.,30.])
        # A hole excludes a measurement. It cannot turn into zero depth.
        support,obs,_=f.reconstruct(z,n,z>0,hi.shape)
        self.assertEqual(int(support.sum()),16)
        np.testing.assert_allclose(obs[support],.12)
        self.assertEqual(f.numbers(obs,normals,hi,normals,hi>=0,support)["missing"],16)
