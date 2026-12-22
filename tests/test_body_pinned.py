"""An extra geometric degree of freedom must not invent a new observation."""
import unittest
from dataclasses import replace

import numpy as np

from tests.body_imports import study_imports
from tests.test_body_sensor import camera

with study_imports():
    import h3_edge_detail as detail
    from h3_edge_audit import select,readout
    from h3_refine import split
    from sculpt.surface import Surface
    from depth.integration import pinned,projective
    from depth.rays import face_geometry


class Fixed(unittest.TestCase):
    xy = np.array([[0,0],[0,20],[20,20],[20,0],[10,10]],float)
    faces = np.array([[0,1,4],[1,2,4],[2,3,4],[3,0,4]])
    z = np.array([0.,0.,0.,0.,.002])

    def setUp(self):
        self.cam = camera(.9)
        self.pos = self.cam.unproject(np.column_stack([self.xy,self.z]))
        self.n = face_geometry(self.pos,self.faces)[0]

    def test_exact_boundary_and_reduced_system(self):
        ring = pinned.boundary(self.faces,len(self.xy))
        np.testing.assert_array_equal(ring,[0,1,2,3])
        free = np.ones(5,bool)
        free[ring] = False
        start = np.zeros(5)
        job = projective.objective(self.xy,self.faces,self.cam,start,start,start,
                                   np.ones(5)*1.e-5,self.n,length=.08,motion=1.e-6)
        fitted,trace = pinned.solve(job,free)
        np.testing.assert_array_equal(fitted[ring],start[ring])
        self.assertAlmostEqual(fitted[4],self.z[4],places=6)
        self.assertLess(trace[-1],trace[0])
        with self.assertRaises(ValueError):
            pinned.solve(job,free*False)
        with self.assertRaises(ValueError):
            pinned.boundary(np.vstack([self.faces,self.faces[:1]]),5)

    def test_all_free_agrees_with_direct_normal_equations(self):
        prior = self.z+.0003
        job = projective.objective(self.xy,self.faces,self.cam,prior,self.z,self.z,np.ones(5),self.n)
        expected,_ = job.solve(3)
        actual,_ = pinned.solve(job,np.ones(5,bool))
        np.testing.assert_allclose(actual,expected,rtol=1.e-8,atol=1.e-11)

    def test_refinement_preserves_integrated_area(self):
        base = projective.coefficients(self.xy,self.faces,self.cam)[1]
        xy,t = split(self.xy,self.faces,np.arange(5)==4)
        after = projective.coefficients(xy,t,self.cam)[1]
        a = pinned.area_weighted(self.faces,base,5)
        b = pinned.area_weighted(t,after,len(xy))
        self.assertAlmostEqual(a.sum(),400.)
        self.assertAlmostEqual(b.sum(),400.)
        np.testing.assert_array_equal(pinned.boundary(t,len(xy)),[0,1,2,3])
        with self.assertRaises(ValueError):
            pinned.area_weighted(t,after[:-1],len(xy))

    def test_no_loss_of_prior_edge_coordinates(self):
        old = Surface(self.pos.astype("f").astype(float),self.faces,np.zeros(5))
        xyz = self.cam.unproject(np.column_stack([self.xy,self.z-.001]))
        new = replace(old,xyz=xyz.astype("f").astype(float))
        result,ring = detail.interior(self.cam,old,new,reach=8.)
        np.testing.assert_array_equal(result.xyz[ring],old.xyz[ring])
        np.testing.assert_array_equal(result.xyz[4],new.xyz[4])
        xyz[4,0] += .003
        with self.assertRaises(ValueError):
            detail.interior(self.cam,old,replace(new,xyz=xyz))

    def test_a_dark_line_alone_has_no_fold_signal(self):
        image = np.full((140,64),140.)
        image[41] = 100
        x,y = select(image,0,0,(10,50,40,0.))
        np.testing.assert_array_equal(y,41)
        box = (0,0,64,140)
        field = np.zeros((140,64,3),"f")
        field[...,1] = (np.arange(140)[:,None]-41)/1024
        field[...,2] = np.sqrt(1.-field[...,1]**2)
        readings = readout(field,box,[(x,y)])
        for k in ("short","long","nearby"):
            self.assertEqual(readings[k],[0.])
        field[41+4,:,1] += .02
        field[41-4,:,1] -= .02
        crease = readout(field,box,[(x,y)])
        self.assertAlmostEqual(crease["short"][0],np.degrees(.04),places=4)
        self.assertEqual(crease["nearby"],[0.])
        field[45,20] = 0.
        with self.assertRaises(ValueError):
            readout(field,box,[(x,y)])
        with self.assertRaises(ValueError):
            select(image,0,0,(10,50,6,0.))

    def test_a_constant_plane_does_not_request_more_triangles(self):
        field = np.zeros((32,32,3),"f")
        field[...,2] = 1.
        self.assertFalse(detail.bending(field).any())
        field[:,5,0] = .2
        score = detail.bending(field)
        self.assertGreater(score[12,5],1.)
        self.assertFalse(score[:,15:].any())
