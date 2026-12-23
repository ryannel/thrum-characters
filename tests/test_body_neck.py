"""Sparse corner evidence and the lower head window."""
import unittest
from unittest.mock import patch

import numpy as np

from tests.body_imports import study_imports
from tests.test_body_sensor import camera

with study_imports():
    import h3_neck_fit as neck
    from h3_jaw_fit import Crossing
    from depth.integration import fan, sampled, projective


class MeasuredCorners(unittest.TestCase):
    def setUp(self):
        xy = np.array([[0,0],[0,20],[20,20],[20,0],[10,10]],float)
        self.faces = np.array([[0,1,4],[1,2,4],[2,3,4],[3,0,4]])
        z = np.array([0.,0.,0.,0.,.002])
        self.normal = np.array([[0.,0.,1.],[.05,0.,1.],[0.,.1,1.],
                                [-.1,0.,1.],[.05,.05,1.]])
        self.base = projective.objective(xy,self.faces,camera(.9),z,z,z,np.ones(5),
                                        self.normal[self.faces].sum(axis=1),gain=0.)
        self.some = np.array([True,False,True,False,True])
        self.w = self.base.start.copy()

    def compare(self,first,second):
        a,b = first.evaluate(self.w,True,chunk=2),second.evaluate(self.w,True)
        np.testing.assert_allclose(a[0],b[0],atol=1.e-10)
        np.testing.assert_allclose(a[1],b[1],atol=1.e-10)
        np.testing.assert_allclose(a[2].toarray(),b[2].toarray(),atol=1.e-10)

    def test_all_measurements_equal_existing_operator(self):
        self.compare(sampled.constrain(self.base,self.normal,np.ones(5,bool)),
                     fan.constrain(self.base,self.normal,gain=1.2))

    def test_no_measurements_preserve_planes(self):
        self.compare(sampled.constrain(self.base,self.normal,np.zeros(5,bool)),self.base)

    def test_unmeasured_vertices_have_no_influence(self):
        corrupt = self.normal.copy()
        corrupt[~self.some] = np.nan
        self.compare(sampled.constrain(self.base,corrupt,self.some),
                     sampled.constrain(self.base,self.normal,self.some))

    def test_corner_contributions_add_without_rescaling(self):
        value = lambda mask: sampled.constrain(self.base,self.normal,mask).evaluate(self.w,False)
        self.assertAlmostEqual(value(self.some)+value(~self.some),
                               value(np.ones(5,bool))+self.base.evaluate(self.w,False))

    def test_gradient_and_chunks(self):
        job = sampled.constrain(self.base,self.normal,self.some)
        value,grad,_ = job.evaluate(self.w,True,chunk=3)
        self.assertAlmostEqual(job.evaluate(self.w,False,chunk=1),value)
        terms = [(job.evaluate(self.w+d,False)-job.evaluate(self.w-d,False))/2.e-6
                 for d in np.eye(5)*1.e-6]
        np.testing.assert_allclose(grad,terms,atol=1.e-6,rtol=1.e-6)

    def test_only_the_broad_constraint_is_scaled(self):
        active = np.array([0.,.1,.2,1.])
        def energy(weight):
            return sampled.constrain(self.base,self.normal,self.some,weight=weight).evaluate(self.w,False)
        self.compare(sampled.constrain(self.base,self.normal,self.some,weight=active*0.),self.base)
        self.assertAlmostEqual(energy(active)+energy(1.-active),energy(None)+energy(active*0.))
        for bad in (active*2.,active[:-1],active+np.nan):
            with self.assertRaises(ValueError):
                energy(bad)

    def test_invalid_measurement_or_mask(self):
        for mask in (self.some[:-1],self.some.astype(float)):
            with self.assertRaises(ValueError):
                sampled.constrain(self.base,self.normal,mask)
        self.normal[2] = 0.
        with self.assertRaises(ValueError):
            sampled.constrain(self.base,self.normal,self.some)


class JawMargin(unittest.TestCase):
    def test_curve_margin_and_open_edge(self):
        p = np.array([[110,99],[110,112],[110,115],[110,120],[120,120],[121,120]],float)
        q = np.tile([[300.,800.]],(len(p),1))
        boundary = np.array([4])
        field = np.zeros((1024,768,3))
        edge = Crossing(100,120,np.polynomial.Polynomial([100.]),0.)
        with patch.object(neck.lines,"confidence",return_value=np.ones(field.shape[:2])):
            w,gap = neck.confidence(p,q,boundary,(1024,768),list((0,0,*neck.SIZE)),field,edge)
        self.assertEqual(gap,15.)
        self.assertTrue(0<w[2]<1.)
        np.testing.assert_array_equal(w[[0,1,3,4,5]],[0.,0.,1.,0.,0.])

    def test_reject_empty_or_missing_evidence(self):
        p = np.array([[110.,123.]])
        edge = Crossing(100,120,np.polynomial.Polynomial([100.]),0.)
        with self.assertRaises(ValueError):
            neck.confidence(p,np.array([[300.,800.]]),np.array([0]),(1024,768),
                            [0,0,*neck.SIZE],np.zeros((1024,768,3)),edge)
