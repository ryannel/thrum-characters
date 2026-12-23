"""Native measurements and camera rays on a fitted surface."""
import unittest

import numpy as np

from tests.body_imports import study_imports
from tests.test_body_sensor import camera,plane

with study_imports():
    from depth.integration import observations as obs,projective


class ExtraRanges(unittest.TestCase):
    def setUp(self):
        self.xy=np.array([[20.,27.],[20.,40.],[40.,27.]])
        self.tri=np.array([[0,1,2]])
        self.n=np.array([.22,-.12,1.])
        self.n/=np.linalg.norm(self.n)
        self.samples=np.array([[27.,32.],[20.,28.],[30.,33.5]])
        self.faces=np.repeat(self.tri,3,axis=0)

    def test_inverse_depth_on_the_plane_including_shared_edges(self):
        for k in (0.,.9):
            c=camera(k)
            z=plane(c,*self.xy.T,self.n)
            weights=obs.barycentric(self.xy[self.faces],self.samples)
            w=weights@projective.coordinates(c,z)
            expected=plane(c,*self.samples.T,self.n)
            np.testing.assert_allclose(w/(c.scale+k*w),expected,atol=2.e-15)
            self.assertEqual(weights[1,2],0.)
            self.assertEqual(weights[2,0],0.)
        with self.assertRaises(ValueError):
            obs.barycentric(self.xy[self.faces],self.samples+10)
        with self.assertRaises(ValueError):
            obs.barycentric(np.zeros((1,3,2)),self.samples[:1])

    def test_incidence_is_with_the_pixel_ray_and_is_invariant_to_resampling(self):
        c=camera(1.)
        pix=np.array([[20.,27.],[148.,27.],[-108.,27.]])
        normals=np.tile([1.,0.,0.],(3,1))
        expected=np.array([0.,-1.,1.])/np.sqrt(2.)
        np.testing.assert_allclose(obs.incidence(c,pix,normals),expected)
        np.testing.assert_allclose(obs.incidence(c.resample(2),2*pix+.5,2*normals),expected)
        np.testing.assert_allclose(obs.incidence(camera(0.),pix,normals),0.)
        with self.assertRaises(ValueError):
            obs.incidence(c,pix,0*normals)

    def test_range_gradient_by_finite_differences(self):
        c=camera()
        z=plane(c,*self.xy.T,self.n)
        prior=projective.objective(self.xy,self.tri,c,z,z,z,np.ones(3),self.n[None])
        target=plane(c,*self.samples.T,self.n)+np.array([.0008,-.012,.03])
        job=obs.observe(prior,self.xy,self.faces,self.samples,target,np.array([1.,.1,.003]))
        x=projective.coordinates(c,z)
        cost,g,h=job.evaluate(x,True)
        self.assertAlmostEqual(cost,job.evaluate(x,False))
        eps=1.e-6
        numeric=[(job.evaluate(x+r*eps,False)-job.evaluate(x-r*eps,False))/(2.*eps) for r in np.eye(3)]
        np.testing.assert_allclose(g,numeric,rtol=2.e-6,atol=1.e-7)
        self.assertGreater(np.linalg.eigvalsh(h.toarray()).min(),0.)
        with self.assertRaises(ValueError):
            obs.observe(prior,self.xy,self.faces,self.samples,target,-np.ones(3))

    def test_vote_is_shared_only_by_the_visible_connected_faces(self):
        f=np.array([[0,1,2],[1,3,2],[3,4,2],[5,6,7]])
        owners=np.array([0,0,1,3])
        bary=np.array([[.2,.3,.5],[1.e-6,.5,.5-1.e-6],[0.,0.,1.],[0.,0.,1.]])
        row,hits,weights=obs.touching(f,owners,bary)
        np.testing.assert_array_equal(row,[0,1,1,2,2,2,3])
        np.testing.assert_array_equal(hits,[0,0,1,0,1,2,3])
        np.testing.assert_allclose(np.bincount(row,weights),1.)
        with self.assertRaises(ValueError):
            obs.touching(f,owners,bary*1.1)

    def test_direct_normal_observation_works_without_a_coincident_height(self):
        c=camera(.7)
        z=plane(c,*self.xy.T,self.n)
        prior=projective.objective(self.xy,self.tri,c,z,z,z,np.ones(3),self.n[None])
        target=np.array([[.4,.15,1.]])
        job=obs.directions(prior,self.xy,self.tri,target,np.ones(1))
        x=projective.coordinates(c,z)
        cost,g,h=job.evaluate(x,True)
        self.assertAlmostEqual(cost,job.evaluate(x,False))
        eps=1.e-6
        numeric=[(job.evaluate(x+r*eps,False)-job.evaluate(x-r*eps,False))/(2.*eps) for r in np.eye(3)]
        np.testing.assert_allclose(g,numeric,rtol=2.e-6,atol=1.e-7)
        self.assertGreater(np.linalg.eigvalsh(h.toarray()).min(),0.)
        with self.assertRaises(ValueError):
            obs.directions(prior,self.xy,self.tri,0.*target,np.ones(1))
