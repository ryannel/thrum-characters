"""A connector has area and topology but cannot supply new directions."""
import unittest

import numpy as np

from tests.body_imports import study_imports
from tests.test_body_sensor import camera

with study_imports():
    import h3_jaw_fit
    from depth.integration import angular, crease, projective
    from depth.section import raster_camera
    from sculpt.surface import Surface


class Crease(unittest.TestCase):
    def setUp(self):
        y,x = np.mgrid[:9,:11]
        self.xy = np.column_stack((x.ravel(),y.ravel())).astype(float)
        _,i,j,k = angular.cells(np.ones(x.shape,bool))
        self.faces = np.column_stack((i,j,k))
        self.sign = (y-3.1-.01*x**2).ravel()
        self.panel = crease.subdivide(self.xy,self.faces,self.sign)
        self.camera = camera()

    def test_exact_projected_area_and_shared_edges(self):
        p = self.panel
        _,before = projective.coefficients(self.xy,self.faces,self.camera)
        _,after = projective.coefficients(p.xy,p.faces,self.camera)
        self.assertAlmostEqual(before.sum(),after.sum())
        self.assertGreater(after[p.connector].sum(),0.)
        np.testing.assert_array_equal(p.xy[:len(self.xy)],self.xy)
        crease.require_open_ends(p,np.arange(len(self.xy)),self.faces)
        mesh = Surface(np.column_stack((p.xy,np.zeros(len(p.xy)))),p.faces,np.zeros(len(p.xy)))
        topo = mesh.topology()
        self.assertEqual((topo["components"],topo["nonmanifoldEdges"]),(1,0))
        self.assertEqual(topo["boundaryEdges"],2*(8+10)+4)
        # One added neighbour would leave a T junction if we stopped here.
        endpoints = p.parents.reshape(-1,2)
        a,b = next((a,b) for a,b in endpoints if self.xy[a,0]==self.xy[b,0]==0)
        with self.assertRaises(ValueError):
            crease.require_open_ends(p,np.arange(len(self.xy)),np.vstack((self.faces,[a,b,len(self.xy)])))

    def test_two_flat_faces_retain_their_own_heights(self):
        panel = self.panel
        height = np.where(self.sign[np.r_[np.arange(len(self.sign)),panel.parents]]<0,.06,.02)
        n = np.tile([0.,0.,1.],(len(panel.faces),1))
        terms = projective.objective(panel.xy,panel.faces,self.camera,height,height,height,
                                     np.ones(len(height)),n,length=.01)
        terms.area[panel.connector] = 0.
        seed = crease.tangent_seed(terms,panel.xy)
        expected = projective.coordinates(self.camera,height)
        np.testing.assert_allclose(seed,expected,atol=1.e-12)
        self.assertAlmostEqual(terms.evaluate(seed,False),0.,places=10)
        np.testing.assert_allclose(panel.order(height),.04)
        with self.assertRaises(ValueError):
            panel.order(-height)
        points = np.column_stack((panel.xy,height))
        hit,_,depth = raster_camera(self.camera,points,panel.faces,11,9)
        self.assertTrue((hit[1:-1,1:-1]>=0).all())
        np.testing.assert_allclose(depth[1:-1,1:-1],height[:99].reshape(9,11)[1:-1,1:-1],atol=1.e-7)

    def test_observed_only_limit_and_gradient(self):
        z = np.full(len(self.xy),.04)
        terms = projective.objective(self.xy,self.faces,self.camera,z,z,z,
                   np.ones(len(z)),np.tile([0.,0.,1.],(len(self.faces),1)))
        seen = np.arange(len(z))%2==0
        with self.assertRaises(ValueError):
            crease.Limited(**vars(terms),observed=seen[:-1])
        job = crease.Limited(**vars(terms),observed=seen)
        w = projective.coordinates(self.camera,z+.019)
        v,gradient,h = job.evaluate(w,True)
        v0,g,m = terms.evaluate(w,True)
        self.assertGreater(v,v0)
        np.testing.assert_array_equal(gradient[~seen],g[~seen])
        self.assertTrue(((h-m).diagonal()[seen]>0).all())
        self.assertAlmostEqual(v,job.evaluate(w,False),places=11)
        delta = np.cos(np.arange(len(z)))*1.e-5
        a = job.evaluate(w+delta,False)
        b = job.evaluate(w-delta,False)
        self.assertAlmostEqual((a-b)/2,gradient@delta,places=9)

    def test_constant_distance_preserves_the_line_on_oblique_edges(self):
        x,y = self.xy.T
        phi = (y-.32*x-2.125)/np.hypot(.32,1.)
        p = crease.subdivide(self.xy,self.faces,phi,half_distance=.008)
        i,j = p.xy[len(x):].T
        measured = (j-.32*i-2.125)/np.hypot(.32,1.)
        # At x=9 an existing vertex falls inside the strip. Each new pair
        # must still fit inside its edge, even if the width must change.
        regular = (np.abs(phi[p.parents.reshape(-1,2)])>1.6*.008).all(axis=1)
        self.assertTrue(regular.any() and (~regular).any())
        np.testing.assert_allclose(measured[::2][regular],-.008,atol=1.e-10)
        np.testing.assert_allclose(measured[1::2][regular],.008,atol=1.e-10)
        pair = phi[p.parents.reshape(-1,2)]
        self.assertTrue((pair[:,0]<measured[::2]).all())
        self.assertTrue((measured[::2]<measured[1::2]).all())
        self.assertTrue((measured[1::2]<pair[:,1]).all())
        _,area = projective.coefficients(p.xy,p.faces,self.camera)
        self.assertAlmostEqual(area.sum(),80.)
        with self.assertRaises(ValueError):
            crease.subdivide(self.xy,self.faces,phi,half_distance=0.)

    def test_no_guess_without_one_anchored_trace(self):
        for phi in [np.ones_like(self.sign),self.sign*np.nan,self.sign*(self.xy[:,1]-6.2)]:
            with self.assertRaises(ValueError):
                crease.subdivide(self.xy,self.faces,phi)
        with self.assertRaises(ValueError):
            crease.subdivide(self.xy,self.faces,self.sign,width=0.)
        blank = np.zeros((500,360),dtype="f")
        with self.assertRaises(ValueError):
            h3_jaw_fit.trace(blank,blank,[0,0,5632,8448])
