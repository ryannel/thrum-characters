"""An open silhouette uses directed boundary edges and actual perspective rays."""
from dataclasses import replace
from types import SimpleNamespace
import unittest

import numpy as np
from scipy import sparse
from tests.body_imports import study_imports
from tests.test_body_sensor import camera

with study_imports():
    import h3_opening_fit as fit
    from depth.integration import contour, projective


class Contour(unittest.TestCase):
    def setUp(self):
        self.xy = np.array([[11.,32.],[12.,32.2],[15.,32.3],[15.,24.],[11.,24.]])
        self.faces = np.array([[0,1,4],[1,2,3],[1,3,4]])
        self.mask = np.ones(5,bool)

    def test_intersection_of_observations_and_already_good_heights(self):
        z = np.zeros(7)
        a = np.array([4.,-4.,-6.,.4,4.,1.,np.nan])*.001
        b = np.array([3.,-5.,7.,6.,-.3,8.,np.nan])*.001
        active = np.isfinite(a)
        end,lock = fit.targets(z,a,b,active)
        np.testing.assert_allclose(end,[.003,-.004,0.,.0004,0.,.001,0.])
        np.testing.assert_array_equal(lock,[0,0,0,1,1,1,0])
        with self.assertRaises(ValueError):
            fit.targets(z,a,b,np.ones_like(active))

    def test_projected_diagonals_do_not_form_a_contour(self):
        chain = contour.triples(self.faces,self.mask,self.mask)
        np.testing.assert_array_equal(chain,[[4,0,1],[0,1,2],[1,2,3],[2,3,4],[3,4,0]])
        # Points at the ends of two different open banks are not neighbours.
        other = self.faces+5
        two = np.r_[self.mask,self.mask]
        active = np.tile([False,True,False,False,False],2)
        np.testing.assert_array_equal(contour.triples(np.r_[self.faces,other],two,active),
                                      [[0,1,2],[5,6,7]])
        only = np.array([True,True,True,False,False])
        np.testing.assert_array_equal(contour.triples(self.faces,only,self.mask),[[0,1,2]])

    def test_reject_ambiguous_chains_and_bad_evidence(self):
        with self.assertRaises(ValueError):
            contour.triples(np.r_[self.faces,self.faces[:1]],self.mask,self.mask)
        with self.assertRaises(ValueError):
            contour.triples(np.array([[0,1,2],[0,3,4]]),self.mask,self.mask)
        with self.assertRaises(ValueError):
            contour.triples(self.faces,self.mask,~self.mask)
        body = self.empty(camera())
        for chain in ([[0,0,1]],[[0,1,0]],[[-1,0,1]],[[0,1,5]]):
            with self.assertRaises(ValueError):
                contour.constrain(body,self.xy,np.array(chain),gain=.3,tolerance=.1)

    @staticmethod
    def empty(cam):
        def evaluate(w,full):
            return (0.,np.zeros(len(w)),sparse.csr_matrix((len(w),len(w)))) if full else 0.
        return SimpleNamespace(camera=cam,start=np.zeros(5),evaluate=evaluate)

    def test_derivative_of_actual_turn_in_both_projections(self):
        t = .7
        r = [[np.cos(t),0.,np.sin(t)],[0.,1.,0.],[-np.sin(t),0.,np.cos(t)]]
        for k in (0.,.72):
            cam = replace(camera(k),R=np.array(r))
            chain = contour.triples(self.faces,self.mask,self.mask)
            case = contour.constrain(self.empty(cam),self.xy,chain,gain=2.,tolerance=.1)
            w = projective.coordinates(cam,[.1,.08,.11,.14,.12])
            value,g,H = case.evaluate(w,True)
            self.assertGreater(value,0.)
            self.assertAlmostEqual(case.evaluate(w,False),value)
            for direction in np.eye(len(w)):
                plus = case.evaluate(w+1.e-5*direction,False)
                minus = case.evaluate(w-1.e-5*direction,False)
                self.assertAlmostEqual((plus-minus)/2.e-5,direction@g,places=7)
            np.testing.assert_allclose(H.toarray(),H.T.toarray(),atol=1.e-12)
            self.assertGreaterEqual(np.linalg.eigvalsh(H.toarray()).min(),-1.e-12)

    def test_projected_corner_and_straight_line_are_free(self):
        cam = camera(.9)
        x = self.xy.copy()
        x[:3,1] = 32.
        case = contour.constrain(self.empty(cam),x,np.array([[0,1,2],[1,2,3]]),
                                 gain=1.,tolerance=.05)
        # Affine inverse depth lifts to a straight line even off the principal ray.
        w = x[:,0]*.2-2.
        w[3] = 25.
        self.assertAlmostEqual(case.evaluate(w,False),0.)
        w[1] += .5
        self.assertGreater(case.evaluate(w,False),.01)
