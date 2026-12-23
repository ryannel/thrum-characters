"""Only anomalous depth jumps on a connected boundary should contribute."""
from types import SimpleNamespace
import unittest

import numpy as np
from scipy import sparse
from tests.body_imports import study_imports
from tests.test_body_sensor import camera

with study_imports():
    import h3_scalp_fit as fit
    from depth.integration import rim


class Crown(unittest.TestCase):
    def setUp(self):
        self.xy = np.column_stack(([0.,1.,2.,4.,5.,8.,12.,16.,20.],np.zeros(9)))
        self.chain = np.array([[i,i+1,i+2] for i in range(7)])
        def evaluate(w,full):
            return (0.,np.zeros(len(w)),sparse.csr_matrix((len(w),len(w)))) if full else 0.
        self.body = SimpleNamespace(camera=camera(),start=np.zeros(9),evaluate=evaluate)

    def test_strides_stop_at_a_cut(self):
        np.testing.assert_array_equal(rim.stride(self.chain,9,3),[[0,3,6],[1,4,7],[2,5,8]])
        cut = self.chain[[0,1,2,4,5,6]]
        np.testing.assert_array_equal(rim.stride(cut[::-1],9,2),[[4,6,8],[0,2,4]])
        with self.assertRaises(ValueError):
            rim.stride(cut,9,3)
        with self.assertRaises(ValueError):
            rim.stride(np.r_[self.chain,self.chain[:1]],9,1)

    def test_straight_slope_and_small_features_are_free(self):
        guard = rim.guard(self.body,self.xy,self.chain,spans=(1,3),gain=.6,tolerance=.45)
        w = 3.*self.xy[:,0]+.5
        np.testing.assert_allclose(guard.operator@w,0.,atol=1.e-12)
        w[4] += .4
        value,g,H = guard.evaluate(w,True)
        self.assertEqual(value,0.)
        np.testing.assert_array_equal(g,0.)
        self.assertEqual(H.nnz,0)

    def test_derivatives_and_large_excursions(self):
        guard = rim.guard(self.body,self.xy,self.chain,spans=(1,3),gain=.08,tolerance=.45)
        w = 2.*self.xy[:,0]+np.array([0.,0.,.1,-.2,2.,-.8,0.,0.,-.1])
        value,g,H = guard.evaluate(w,True)
        self.assertGreater(value,0.)
        self.assertAlmostEqual(value,guard.evaluate(w,False))
        self.assertGreaterEqual(np.linalg.eigvalsh(H.toarray()).min(),-1.e-12)
        self.assertAlmostEqual(g.sum(),0.)
        for i,d in enumerate(np.eye(len(w))):
            a,x,_ = guard.evaluate(w-1.e-6*d,True)
            b,y,_ = guard.evaluate(w+1.e-6*d,True)
            self.assertAlmostEqual(g[i],(b-a)/2.e-6)
            np.testing.assert_allclose(H@d,(y-x)/2.e-6,atol=1.e-8)

    def test_repeat_depth_disputes_and_close_hits_are_fixed(self):
        p = SimpleNamespace(chart=np.zeros((8,3)),active=np.array(7*[True]+[False]),
            first=.001*np.array([1.,2.,-3.,3.,5.,3.,np.nan,2.]),
            mean=.001*np.array([3.,-.8,5.,-4.,-6.,4.,np.nan,2.]),
            observed=np.array(6*[True]+[False,True]))
        np.testing.assert_array_equal(fit.movable(p),[0,0,0,1,0,1,1,0])

    def test_invalid_span_or_coincident_edge(self):
        for spans in ((1,1),(),(0,),(-1,),(5,)):
            with self.assertRaises(ValueError):
                rim.guard(self.body,self.xy,self.chain,spans=spans,gain=.08,tolerance=.45)
        xy = self.xy.copy()
        xy[1] = xy[0]
        with self.assertRaises(ValueError):
            rim.offsets(xy,self.chain)
