"""Analytic exterior clearance tests at model scale and without captures."""
import sys
import unittest
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'pipeline'))
from sculpt.sockets import closest,ceiling,clearance,seat,safe_center,nearby


class EyeClearance(unittest.TestCase):
    def test_face_can_intersect_with_every_vertex_outside(self):
        v = np.array([[-3,-2,.75],[3,-2,.75],[0,4,.75]])
        t = np.array([[0,1,2]])
        c,r = np.zeros(3),np.ones(3)
        check = clearance(v,t,c,r)
        self.assertEqual(check['verticesInside'],0)
        self.assertEqual(check['intersections'],1)
        np.testing.assert_allclose(closest(v[t]),[[0,0,.75]])
        solved = seat(v,t,t,[(c,r,None)])[0]
        self.assertAlmostEqual(solved[0][2],-.251)
        after = clearance(v,t,*solved[:2])
        self.assertEqual(after['intersections'],0)
        self.assertGreater(after['lowerBoundMm'],0)

    def test_first_contact_on_edge_corner_or_no_contact(self):
        p = np.array([[[-1,.6,3],[1,.6,3],[0,2,3]],
                      [[.3,.4,3],[2,.4,3],[.3,1,3]],
                      [[3,4,0],[3,4,1],[4,5,0]]])
        for q in (p,p[:,::-1]):
            actual = ceiling(q)
            np.testing.assert_allclose(actual[:2],[2.2,3.-np.sqrt(.75)])
            self.assertTrue(np.isinf(actual[2]))

    def test_sloped_triangles_first_contact_independent_of_size(self):
        rng = np.random.default_rng(42)
        xy = np.array([[-1,-1],[1,-1],[0.,1.4]])
        for _ in range(24):
            tri = np.c_[xy*rng.uniform(.25,2.),rng.uniform(.5,2.,3)]
            depth = ceiling(tri[None])[0]
            self.assertTrue(np.isfinite(depth))
            for scale in (.001,1,130):
                r = np.array([1.13,.97,1.])*scale
                c = np.array([-.31,.29,.03])*scale
                v = tri*r+c
                t = np.array([[0,1,2]])
                safe = safe_center(v,t,c,r,padding=0.)
                self.assertAlmostEqual((safe[2]-c[2])/r[2],depth,places=9)
                self.assertAlmostEqual(np.linalg.norm(closest((v[t]-safe)/r)[0]),1.,places=9)
                self.assertEqual(clearance(v,t,safe-[0,0,.001*scale],r)['intersections'],0)
                self.assertEqual(clearance(v,t,safe+[0,0,.001*scale],r)['intersections'],1)

    def test_independent_convex_projection_on_general_triangles(self):
        triangles = np.random.default_rng(7).normal(size=(30,3,3))
        for tri,point in zip(triangles,closest(triangles)):
            test = minimize(lambda b:np.sum((b@tri)**2),np.full(3,1/3),
                method='SLSQP',bounds=[(0.,1.)]*3,
                constraints=dict(type='eq',fun=lambda b:b.sum()-1.),tol=1.e-12)
            self.assertTrue(test.success)
            self.assertAlmostEqual(np.sum(point**2),test.fun,places=8)

    def test_rear_skull_and_nonoverlapping_patch_do_not_change_contact(self):
        tri = np.array([[-1,-1,1.],[1,-1,1.],[0,2,1.]])
        v = np.vstack([tri,tri-[0,0,10],tri+[3,0,-.8]])
        t = np.arange(9).reshape(3,3)
        c,r = np.zeros(3),np.ones(3)
        np.testing.assert_array_equal(nearby(v,t,c,r),t[:1])
        np.testing.assert_allclose(safe_center(v,t,c,r),[0,0,-.001],atol=1.e-12)
        with self.assertRaises(ValueError):
            safe_center(v,t[1:],c,r)


if __name__=='__main__':
    unittest.main()
