"""Only an intact measured square may change its diagonal."""
import unittest

import numpy as np
from tests.body_imports import study_imports
from tests.test_body_sensor import camera

with study_imports():
    from depth.integration import diagonals as dx
    from depth.rays import face_geometry
    from h3_direction_checks import pack, dense


class Diagonals(unittest.TestCase):
    def setUp(self):
        self.cam = camera(0.)
        self.mask = np.ones((2,2),bool)
        self.faces = np.array([[0,3,1],[0,2,3]])
        self.other = np.array([[0,2,1],[1,2,3]])
        self.grid = dx.cells(self.faces,self.mask,self.mask)
        self.flat = np.tile([0.,0.,1.],(4,1))

    def position(self, z):
        y,x = np.nonzero(self.mask)
        return self.cam.unproject(np.column_stack([x,y,z]))

    def test_worst_corner_ignores_face_order_and_preserves_winding(self):
        xyz = self.position([0.,0.,0.,.002])
        n = face_geometry(xyz,self.other)[0]
        observation = np.array([n[0],n.mean(axis=0),n.mean(axis=0),n[1]])
        for faces in (self.faces,np.roll(self.faces[::-1],1,axis=1)):
            cells = dx.cells(faces,self.mask,self.mask)
            result,flip,delta = dx.choose(self.cam,xyz,faces,cells,observation)
            self.assertTrue(flip[0])
            self.assertAlmostEqual(delta[0],.001)
            np.testing.assert_array_equal(result[cells.rows[0]],self.other)
            self.assertTrue((face_geometry(xyz,result)[0][:,2]>0).all())

    def test_uniform_plane_has_no_preference(self):
        result,flip,delta = dx.choose(self.cam,self.position(np.zeros(4)),self.faces,self.grid,self.flat)
        np.testing.assert_array_equal(result,self.faces)
        self.assertFalse(flip[0])
        self.assertEqual(delta[0],0.)

    def test_length_cannot_bridge_a_large_jump(self):
        for offset,expected in [(.002,True),(.01,False)]:
            xyz = self.position([0.,0.,0.,offset])
            _,flip,_ = dx.choose(self.cam,xyz,self.faces,self.grid,self.flat,method="length")
            self.assertEqual(flip[0],expected)

    def test_inverse_depth_on_both_diagonals(self):
        z = np.array([[.2,.1,.1,.0]])
        # k=1, w0=.25, w3=0, mean=.125, depth=1/9. Other two are at .1.
        self.assertAlmostEqual(dx.difference(z,1.)[0],1/9-.1)
        self.assertAlmostEqual(dx.difference(z,0.)[0],0.)
        with self.assertRaises(ValueError):
            dx.difference(z,5.)

    def test_incomplete_triangles_and_subdivision_are_ineligible(self):
        for t in (self.faces[:1],self.other,np.array([[0,3,1],[0,2,4],[4,2,3]])):
            self.assertEqual(len(dx.cells(t,self.mask,self.mask).x),0)
        edit = self.mask.copy()
        edit[1,0] = False
        self.assertEqual(len(dx.cells(self.faces,self.mask,edit).rows),0)
        with self.assertRaises(ValueError):
            dx.cells(np.vstack([self.faces,self.faces]),self.mask,self.mask)

    def test_compared_rays_have_distinct_control_and_validation_codes(self):
        grid = np.array([[0,1,2,3,4,4,4]],np.uint8)
        valid = np.array([[False]*5+[True,True]])
        mask = np.array([False,True])
        angle = np.array([0,3],np.uint8)
        result = pack(grid,valid,angle,angle,angle,mask)
        np.testing.assert_array_equal(result,[[0,1,2,3,4,5,132]])
        with self.assertRaises(ValueError):
            pack(grid,valid,angle,angle+1,angle,mask)
        with self.assertRaises(ValueError):
            pack(grid,np.roll(valid,2),angle,angle,angle,mask)

    def test_dense_grid_must_sample_interiors(self):
        from types import SimpleNamespace
        shape = (5,5)
        view = SimpleNamespace(z=np.zeros(shape),valid=np.ones(shape,bool),camera=self.cam)
        with self.assertRaises(ValueError):
            dense(view,self.grid,np.ones((4,3,3)))
        # Every ray is on a stamped vertex so no independent interior remains.
        with self.assertRaises(ValueError):
            dense(view,self.grid,np.ones((5,5,3)))

    def test_registration_support_and_order_are_required(self):
        p = self.position([0.,0.,0.,.002])
        for a,b,n in [(p[::-1],self.faces,self.flat),(p,self.other,self.flat),
                      (p,self.faces,np.zeros_like(self.flat))]:
            with self.assertRaises(ValueError):
                dx.choose(self.cam,a,b,self.grid,n)
