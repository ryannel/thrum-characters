"""Visible edge trials on the same camera as the original hollow."""
import unittest
from types import SimpleNamespace

import numpy as np

from tests.body_imports import study_imports
from tests.test_body_sensor import camera

with study_imports():
    import h3_arm_fit as arm
    from depth.integration import bank,projective


class Trace(unittest.TestCase):
    def test_trace_uses_a_sustained_run(self):
        target = np.r_[np.full(40,5),np.arange(6,15)]
        scores = np.zeros((len(target),20))
        scores[np.arange(len(target)),target] = .9
        scores[10,12] = 1.
        path,quality,start = arm.follow(scores,14)
        np.testing.assert_array_equal(path,target)
        self.assertEqual(start,0)
        self.assertTrue((quality==.9).all())

    def test_reject_a_short_edge(self):
        for length in (0,10,16):
            evidence = np.zeros((64,12))
            evidence[:length,5] = 1.
            with self.assertRaises(ValueError):
                arm.follow(evidence,5)

    def test_require_colour_depth_and_opening(self):
        mask = np.ones((180,256),bool)
        rgb = np.full((180,256,3),150,dtype=np.uint8)
        depth = np.zeros(mask.shape)
        joints = np.zeros((7,2))
        joints[5:7] = [[200,30],[56,30]]
        for turn in (-1,1):
            with self.assertRaisesRegex(ValueError,"separation"):
                arm.path(mask,depth,rgb,joints,turn)
        mask[90:,198:205] = False
        image = rgb.copy()
        image[:,198:] = 110
        depth[:,198:] = -.006
        with self.assertRaisesRegex(ValueError,"colour"):
            arm.path(mask,depth,rgb,joints,1)
        with self.assertRaisesRegex(ValueError,"colour"):
            arm.path(mask,np.zeros_like(depth),image,joints,1)
        path,check = arm.path(mask,depth,image,joints,1)
        self.assertEqual(path.side,-1)
        self.assertGreater(check["paired"],30)
        self.assertAlmostEqual(check["dropMm"],6.)


class EdgeOrder(unittest.TestCase):
    def setUp(self):
        self.pairs = np.array([[3,4],[1,2],[5,6]])
        self.xy = np.array([[0.,0.],[.2,.1],[.2,.1],[2.,1.],[2.,1.],[5.,2.5],[5.,2.5]])

    def test_independent_sides_and_unequal_spacing(self):
        op = bank.bending(self.xy,self.pairs,0)
        # Each bank has its own constant slope away from their shared tip.
        h = self.xy[:,1].copy()
        h[self.pairs[:,1]] *= -2.
        np.testing.assert_allclose(op@h,0.,atol=1.e-12)
        h[1] += .1
        self.assertGreater(np.linalg.norm((op@h)[:2]),0.)
        np.testing.assert_allclose((op@h)[2:],0.,atol=1.e-12)

    def test_bad_pair_cannot_replace_the_tip(self):
        for pairs in (np.array([[3,4],[1,1]]),np.array([[0,1],[5,6]]),np.array([[1,4],[3,2]])):
            with self.assertRaises(ValueError):
                bank.bending(self.xy,pairs,0)

    def test_fixed_vertices_and_decreasing_cost(self):
        xy = np.array([[12.,11.],[13.,11.],[12.,12.],[13.,12.]])
        tri = np.array([[0,3,1],[0,2,3]])
        z = np.array([-.012,.001,-.012,-.003])
        plane = projective.objective(xy,tri,camera(.8),z,z,z,np.ones(4),
                                     np.tile([0.,0.,1.],(2,1)))
        free = np.array([False,True,True,False])
        h,cost = bank.Local(plane,free,None,0.).solve(5)
        np.testing.assert_allclose(h[~free],z[~free],atol=1.e-12)
        self.assertGreater(np.linalg.norm(h-z),1.e-6)
        self.assertTrue((np.diff(cost)<0).all())
        with self.assertRaises(ValueError):
            bank.Local(plane,~np.ones(4,dtype=bool),None,0.).solve(3)

    def test_reduced_gradient_includes_the_fixed_tip(self):
        xy = self.xy
        free = np.arange(len(xy))>0
        start = np.linspace(.3,.5,len(xy))
        op = bank.bending(xy,self.pairs,0)
        def objective(w,full):
            return (.5*w@w,w.copy(),bank.sparse.eye(len(w),format="csr")) if full else .5*w@w
        job = bank.Local(SimpleNamespace(evaluate=objective,start=start),free,op,.07)
        value,grad,system = job.evaluate(start[free],True)
        x = np.arange(6)*1.e-5
        after = job.evaluate(start[free]+x,False)
        self.assertAlmostEqual(after,value+x@grad+.5*x@system@x,places=11)
