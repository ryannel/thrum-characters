"""An observed turn must survive without promoting missing or contradictory data."""
import unittest

import numpy as np

from tests.body_imports import study_imports

with study_imports():
    from depth.integration import turns, screened
    from h3_refine import split
    from h3_depth_pairs import levels


class DepthPairs(unittest.TestCase):
    def test_strict_bound_includes_the_shared_endpoint_and_omits_missing_points(self):
        x = np.array([[0.,0.,0.,0.,np.nan]],dtype=np.float32)
        z = np.array([[.001,.001,.005,.020,np.nan]],dtype=np.float32)
        four = np.array([[.002,.00201,.010,.0401,np.nan]],dtype=np.float32)
        valid = np.isfinite(x)
        first,mean,conflict,joint = levels(x,four,z,valid)
        np.testing.assert_array_equal(first,[0,0,1,2])
        np.testing.assert_array_equal(mean,[0,1,1,3])
        np.testing.assert_array_equal(conflict,[0,1,1,3])
        np.testing.assert_array_equal(joint,np.maximum(first,mean))
        with self.assertRaises(ValueError):
            levels(x,four,z,~valid)
        with self.assertRaises(ValueError):
            levels(x,four[:,1:],z,valid)

    def test_joint_miss_without_a_conflict(self):
        x = np.zeros((1,2))
        two = np.array([[.0002,-.0002]])
        z = np.array([[-.0009,-.0011]])
        a,b,conflict,joint = levels(x,two,z,np.ones_like(x,bool))
        np.testing.assert_array_equal(a,[0,1])
        np.testing.assert_array_equal(b,[1,0])
        np.testing.assert_array_equal(conflict,[0,0])
        np.testing.assert_array_equal(joint,[1,1])


class Turns(unittest.TestCase):
    def setUp(self):
        y,x = np.mgrid[:32,:41]
        self.valid = np.ones_like(x,bool)
        self.flat = self.normals(np.zeros_like(x,float))
        self.crease = self.normals(.19*np.tanh((x-20)*.8))

    @staticmethod
    def normals(theta):
        return np.dstack((np.sin(theta),np.zeros_like(theta),np.cos(theta)))

    def test_constant_tilt_or_one_unconfirmed_return_is_insufficient(self):
        for other in (self.flat, self.normals(np.full(self.valid.shape,.2))):
            self.assertFalse(turns.supported(self.crease,other,self.valid).any())
            self.assertFalse(turns.supported(other,self.crease,self.valid).any())

    def test_signed_agreement_requires_a_continuous_stencil(self):
        tilt = self.normals(np.arcsin(self.crease[...,0])+.12)
        w = turns.supported(self.crease,tilt,self.valid)
        self.assertGreater(w[16,20],.99)
        self.assertEqual(w[16,5],0.)
        opposite = self.crease*[-1.,1.,1.]
        self.assertFalse(turns.supported(self.crease,opposite,self.valid).any())
        self.valid[:,20] = False
        self.assertFalse(turns.supported(self.crease,tilt,self.valid).any())

    def test_reject_invalid_fields_and_ignore_background(self):
        broken = self.crease.copy()
        broken[0,0] = np.nan
        with self.assertRaises(ValueError):
            turns.supported(broken,self.crease,self.valid)
        self.valid[0,0] = False
        w = turns.supported(broken,self.crease,self.valid)
        self.assertTrue(np.isfinite(w).all())
        self.assertEqual(w[0,0],0.)
        self.assertTrue((w>=0.).all() and (w<=1.).all())
        with self.assertRaises(ValueError):
            turns.supported(self.flat,self.crease,self.valid,radius=0)

    def test_actual_split_matches_saddle_including_cell_centre(self):
        z = np.array([[.25,-.25],[-.25,.25]])
        y,x = np.indices(z.shape)
        v = np.column_stack((x.ravel(),y.ravel(),z.ravel()))
        v,_ = split(v,np.array([[0,2,3],[0,3,1]]),np.ones(4,bool))
        xy = (v[:,:2]*2).astype(int)
        h = turns.midpoint_grid(z,*xy.T)
        np.testing.assert_array_equal(h,v[:,2])
        self.assertEqual(h[(xy==1).all(axis=1)].item(),.25)
        self.assertEqual(z.mean(),0.)
        with self.assertRaises(ValueError):
            turns.midpoint_grid(z,xy[:,0]-1,xy[:,1])

    def test_midpoint_correction_has_no_residual_on_the_old_diagonal(self):
        z = np.array([[.001,-.001],[-.001,.001]])
        y,x = np.indices((3,3))
        start = turns.midpoint_grid(z,x,y)
        h = screened.integrate(start,self.flat[:3,:3],self.valid[:3,:3],1000.,.005)
        updated = start+(h-start)
        np.testing.assert_allclose(updated,h,atol=1.e-10)
        bilinear = np.array([[.001,0.,-.001],[0.,0.,0.],[-.001,0.,.001]])
        self.assertAlmostEqual((start+h-bilinear-h)[1,1],.001)
