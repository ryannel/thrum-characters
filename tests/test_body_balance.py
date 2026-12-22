"""Small independent controls for reconciling range and triangle directions."""
import unittest
import numpy as np
from tests.body_imports import study_imports

with study_imports():
    from h3_range_balance import registration_bias
    from depth.integration import angular
    import h3_balance_checks as checks


class Calibration(unittest.TestCase):
    def test_only_disagreement_contributes_even_with_sharp_features(self):
        y, x = np.indices((41, 47))
        h = np.random.default_rng(42).normal(size=y.shape)
        observed = h + .03*np.cos((x-y)*np.pi/4) + .002
        valid = np.ones_like(y,bool)
        bias = registration_bias(observed, h, valid)
        np.testing.assert_allclose(bias[5:-5,5:-5],.002,rtol=0,atol=1.e-14)
        np.testing.assert_array_equal(registration_bias(h,h,valid),0.)

    def test_no_bias_leaks_through_a_gap_or_across_an_image_edge(self):
        mask = np.ones((24,32),bool)
        mask[:,16] = False
        measured = np.zeros(mask.shape)
        measured[:,17:] = 1.
        measured[~mask] = np.nan
        bias = registration_bias(measured, np.zeros_like(measured), mask)
        np.testing.assert_allclose(bias[:,:17],0.,atol=1.e-14)
        self.assertEqual(bias[10,24],1)
        self.assertEqual(bias[10,-1],0)
        with self.assertRaises(ValueError):
            registration_bias(measured,measured,np.ones_like(mask))


class SameRay(unittest.TestCase):
    def test_packed_agreement_preserves_direction_and_misses(self):
        data = np.uint8([0,1,2,3,4,4+1+16,4+4,4+12])
        self.assertEqual(checks.bands(checks.simultaneous(data)),[1,3,3])
        with self.assertRaises(ValueError):
            checks.simultaneous(np.uint8([4,36]))

    def test_phase_and_fringe_are_separate(self):
        y,x = np.indices((96,96))
        q = .00001*(x+2*y)
        measured = x>2
        q[:,0] += .02
        self.assertEqual(checks.ripple(q,measured)["bandUm"],0.)
        pattern = .001*np.cos((x-y)*np.pi/4)
        self.assertGreater(checks.ripple(q+pattern,measured)["bandUm"],350.)
        edges = checks.jumps(q,np.ones_like(measured),measured)
        self.assertEqual(edges["fringe"]["axis"],"x")
        self.assertEqual(edges["measured"]["mm"],.02)


class AngularIntegration(unittest.TestCase):
    def test_gradient_and_positive_direction_system(self):
        slopes = np.array([[.2, -.8, -2.4, .11],[.08,.18,2.,-.3]])
        wanted = np.array([[.1,-.4,-2.,.13],[.05,.5,2.,-.2],[1,1,1,1]])
        axes = wanted / np.linalg.norm(wanted,axis=0)
        value, dx, dy, xx, yy, xy = angular.direction(*slopes, axes)
        self.assertTrue(np.all(value>0))
        self.assertTrue(np.all((xx>0)&(yy>0)&(xx*yy>xy*xy)))
        for derivative, u in zip((dx,dy),np.eye(2)):
            def cost(t):
                return angular.direction(*(slopes+t*u[:,None]),axes,full=False)
            np.testing.assert_allclose(derivative,(cost(1.e-6)-cost(-1.e-6))/2.e-6,atol=5.e-9)

    def test_gradients_at_grazing_incidence_and_outside_the_range_interval(self):
        x = np.array([-12.,-4.,-1.,0.,4.,5.,12.])
        value,grad,curvature = angular.excess(x,4.,5.)
        self.assertTrue((curvature>=0).all())
        self.assertTrue((value[1:5]==0).all())
        step = 1.e-5
        plus = angular.excess(x+step,4.,5.)
        minus = angular.excess(x-step,4.,5.)
        for k,expected in enumerate([grad,curvature]):
            np.testing.assert_allclose((plus[k]-minus[k])/(2*step),expected,atol=1.e-9)
        axes = np.array([[.99,0.],[0.,-.99],[.14,.14]])
        axes /= np.linalg.norm(axes,axis=0)
        gx,gy = np.array([4.,1.]),np.array([.25,-3.])
        def cost(t):
            return angular.direction(gx+t,gy,axes,full=False,grazing=.04)
        dx = angular.direction(gx,gy,axes,grazing=.04)[1]
        np.testing.assert_allclose((cost(step)-cost(-step))/(2*step),dx,atol=1.e-8)

    def test_range_guard_ignores_unsupported_values(self):
        y,x = np.indices((19,21))
        z = np.zeros_like(y,dtype=float)
        m = np.ones_like(y,bool)
        measured = x>3
        n = np.broadcast_to([0.,0.,1.],(*z.shape,3))
        original = np.where(measured,.002,np.nan)
        q,_ = angular.fit(z,n,m,measured,1100.,original=original)
        np.testing.assert_array_equal(q,z)
        original[measured] = .014
        q,trace = angular.fit(z,n,m,measured,1100.,original=original)
        self.assertTrue(np.all(np.diff(trace)<0))
        self.assertTrue(np.all((q[measured]>0)&(q[measured]<.014)))
        with self.assertRaises(ValueError):
            angular.fit(z,n,m,m,1100.,original=original)

    def test_two_slopes_and_independent_components(self):
        y,x = np.indices((41,50))
        z = (.375*x-.125*y)/1024
        z[:,27:] += .25
        m = x!=26
        n = np.broadcast_to([-.375,-.125,1.],(*z.shape,3)).copy()
        n[~m] = np.nan
        z[~m] = np.nan
        result,_ = angular.fit(z,n,m,m,1024.)
        np.testing.assert_allclose(result[m],z[m],atol=1.e-8)
        np.testing.assert_array_equal(result[~m],0.)
        with self.assertRaises(ValueError):
            angular.fit(z,n,m,np.ones_like(m),1024.)

    def test_recovers_a_real_fold_at_the_period_of_the_artifact(self):
        y,x = np.indices((96,96))
        valid = np.ones_like(x,bool)
        clean = .00035*np.cos(2*np.pi*x/8)
        dz = -.00035*1000*np.pi/4*np.sin(2*np.pi*x/8)
        n = np.stack([-dz,np.zeros_like(dz),np.ones_like(dz)],axis=-1)
        raw = clean+.002*np.cos(2*np.pi*(x-y)/8)
        target = clean+.5*registration_bias(raw,clean,valid)
        out,trace = angular.fit(target,n,valid,valid,1000.)
        self.assertTrue(np.all(np.diff(trace)<0))
        self.assertGreater(len(trace),1)
        interior = np.s_[10:-10,10:-10]
        self.assertLess(float(np.max(abs(out[interior]-clean[interior]))),.00004)
        self.assertGreater(float(np.ptp(out[interior])),.00064)
        self.assertLess(float(np.ptp(out[interior], axis=0).max()),1.e-6)
