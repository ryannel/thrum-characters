"""Cross-check each single-cue reconstruction against an analytic surface."""
import unittest

import numpy as np
from tests.body_imports import study_imports

with study_imports():
    import h3_patch_controls as controls
    from depth.integration import independent, projective, ray_height


class Independent(unittest.TestCase):
    def test_depth_keeps_every_reading_and_projects_subpixel_rays(self):
        y,x = np.indices((6,7))
        z = (x*.2-y*.5).astype("f")
        mask = (x!=5)|(y!=5)
        z[~mask] = np.nan
        xy = np.vstack([np.column_stack((x[mask],y[mask])),[.5,.5],[5.,5.]])
        out = independent.depth_only(xy,z,mask)
        np.testing.assert_array_equal(out[:-2],z[mask])
        self.assertAlmostEqual(out[-2],-.15,places=7)
        self.assertIn(out[-1],z[mask])
        self.assertTrue(np.isnan(z[5,5]))
        for bad in (mask.astype("f"),~mask,mask[:3],np.zeros_like(mask)):
            with self.assertRaises(ValueError):
                independent.depth_only(xy,z,bad)

    def test_normal_integration_recovers_curvature_up_to_one_constant(self):
        for k in (0.,.34):
            case,z = controls.fixture(k)
            cam,f,xy = case["camera"],case["faces"],case["chart"][:,:2]
            expected = ray_height.encode(cam,z.ravel())
            coeff,_ = projective.coefficients(xy,f,cam)
            p = np.einsum("ijk,ik->ij",coeff[:,:2],expected[f])*cam.scale
            a,b = (xy[f].mean(axis=1)-cam.center).T
            n = np.c_[p,1.+k*(a*p[:,0]-b*p[:,1])/cam.scale]
            n /= np.linalg.norm(n,axis=1)[:,None]
            keep = xy[:,0]<67.
            for size in (4001,160000):
                before = n.copy()
                got,note = independent.normal_only(cam,xy,f,n,keep,block=size)
                self.assertEqual((note["grazing"],note["unsupported"]),(0,0))
                np.testing.assert_array_equal(n,before)
                np.testing.assert_allclose(ray_height.encode(cam,got),expected-np.median(expected[keep]),atol=2.e-10)

    def test_occluded_planes_are_counted_and_isolated_components_fail(self):
        cam = controls.fixture(0.)[0]["camera"]
        xy = np.array([[0.,0.],[0.,1.],[1.,0.],[1.,1.]])
        f = np.array([[0,1,2],[1,3,2]])
        n = np.array([[0.,0.,-1.],[1.,0.,.01]])
        n /= np.linalg.norm(n,axis=1)[:,None]
        valid = np.ones(4,bool)
        h,note = independent.normal_only(cam,xy,f,n,valid)
        self.assertEqual((note["grazing"],note["unsupported"]),(1,1))
        self.assertTrue(np.isfinite(h).all())
        for faces,normal,origin in ((f[:1],n[:1],valid),(f,n*2,valid),(f[:,::-1],n,valid),(f,n,~valid)):
            with self.assertRaises(ValueError):
                independent.normal_only(cam,xy,faces,normal,origin)


if __name__=="__main__":
    unittest.main()
