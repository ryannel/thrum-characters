"""Inverse-depth fitting must move real planes correctly, including an off-axis crop."""
import unittest

import numpy as np

from tests.body_imports import study_imports
from tests.test_body_sensor import camera, plane

with study_imports():
    import h3_coupled_fit as fitting
    from depth.integration import projective, angular
    from depth.rays import face_geometry


class Projective(unittest.TestCase):
    xy = np.array([[1.,8.],[20.,55.],[44.,5.],[40.,49.]])
    faces = np.array([[0,1,2],[1,3,2]])
    z = np.array([.03,.22,-.1,.07])

    def setUp(self):
        self.camera = camera()
        self.normal = self.directions(self.camera)

    def directions(self,c):
        points = c.unproject(np.column_stack([self.xy,self.z]))
        return face_geometry(points,self.faces)[0]

    def test_exact_direction_of_either_projected_triangle(self):
        for c in (camera(0.),camera(.8),camera(2.),camera(1.).resample(2.,(80,45))):
            a,weight = projective.coefficients(self.xy,self.faces,c)
            w = projective.coordinates(c,self.z)
            result,_ = projective.normals(a,w[self.faces])
            np.testing.assert_allclose(result,self.directions(c),atol=2.e-14)
            self.assertTrue(np.all(weight>0.))
        with self.assertRaises(ValueError):
            projective.coefficients(self.xy,self.faces[:,::-1],self.camera)
        with self.assertRaises(ValueError):
            projective.coordinates(camera(5.),self.z)

    def test_full_depth_and_angle_gradient_with_active_range_wall(self):
        job = projective.objective(self.xy,self.faces,self.camera,self.z+.003,self.z+.01,self.z,
                                   np.ones_like(self.z),self.normal)
        w = projective.coordinates(self.camera,self.z)+np.array([.8,-1.2,.9,1.3])
        value,grad,hessian = job.evaluate(w,True,chunk=1)
        self.assertAlmostEqual(job.evaluate(w,False),value,places=10)
        self.assertTrue(np.all(np.linalg.eigvalsh(hessian.toarray())>0))
        step = 1.e-5
        raw = [(job.evaluate(w+step*v,False)-job.evaluate(w-step*v,False))/(2*step)
               for v in np.eye(len(w))]
        np.testing.assert_allclose(grad,raw,atol=1.e-6,rtol=1.e-6)
        np.testing.assert_allclose(hessian.toarray(),hessian.T.toarray(),atol=1.e-11)

    def test_robust_camera_estimate_against_known_plane(self):
        c = camera(.9)
        v,u = np.mgrid[:60,:46].astype(float)
        axis = np.array([-.31,.29,1.])
        axis /= np.linalg.norm(axis)
        z = plane(c,u,v,axis)
        n = np.broadcast_to(axis,(*v.shape,3)).copy()
        mask = (v>3)&(v<56)&(u>3)&(u<42)
        estimate = fitting.regress(z,n,mask,c.scale,c.center)
        self.assertAlmostEqual(estimate,.9,places=4)
        n[8:11,8:11] = [1.,0.,0.]
        self.assertLess(abs(fitting.regress(z,n,mask,c.scale,c.center)-.9),.01)
        with self.assertRaises(ValueError):
            fitting.regress(z*0,n,mask,c.scale,c.center)

    def test_supported_fine_turn_survives_disagreement_in_depth(self):
        # The coherent short wave runs along X. The erroneous depth pattern
        # at the same frequency runs diagonally. No frequency band is removed.
        v,u = np.mgrid[:30,:42]
        cam = camera(.75)
        z = .08+.00035*np.sin(u*np.pi/4)+.0001*v
        bad = z+.0006*np.sin((u+v)*np.pi/4)
        xy = np.column_stack((u.ravel(),v.ravel()))
        _,i,j,k = angular.cells(np.ones_like(v,bool))
        faces = np.column_stack((i,j,k))
        n = face_geometry(cam.unproject(np.column_stack((xy,z.ravel()))),faces)[0]
        job = projective.objective(xy,faces,cam,bad.ravel(),bad.ravel(),bad.ravel(),
                                   np.ones(z.size),n,length=.03,motion=.0005)
        height,costs = job.solve(9)
        self.assertTrue(np.all(np.diff(costs)<0))
        self.assertGreater(len(costs),1)
        h = height.reshape(z.shape)
        start = np.linalg.norm(bad-z)
        self.assertLess(np.linalg.norm(h-z),.08*start)
        wave = np.sin(u*np.pi/4)
        change = np.sum((h-z)*wave)/np.sum(wave*wave)
        self.assertLess(abs(change),.00001)

    def test_reject_invalid_targets(self):
        for n in (self.normal*0,self.normal*np.nan):
            with self.assertRaises(ValueError):
                projective.objective(self.xy,self.faces,self.camera,self.z,self.z,self.z,
                                     np.ones_like(self.z),n)
        with self.assertRaises(ValueError):
            fitting.regress(np.ones((8,10)),np.ones((8,10,3)),np.zeros((8,10),bool),10.,[4.,4.])
