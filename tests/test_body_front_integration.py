"""Analytic controls for the same masked integrator and head stamp used on Orla."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, 'path', [str(ROOT/'proof/83-body'), str(ROOT/'pipeline'), *sys.path]):
    from h3_first_sheet import integrate, projection
    import h3_front_signal as signal
    from depth.camera import Camera
    from depth.rays import View
    from sculpt.sequence import as_surface, stamp
    from sculpt.surface import unit


def plane():
    y,x = np.indices((19,15))
    z = (x*.25-y*.125)/16.
    a = unit(np.full((*y.shape,3),[-.25,-.125,1.]))
    valid = (x>0)&(x<14)&(x!=8)&(y>0)&(y<18)
    return z,a,valid


class Integration(unittest.TestCase):
    def test_native_four_pixel_interference_is_detected_without_modifying_input(self):
        y,x = np.indices((67,72))
        keep = (x>2)&(x<68)&(y>4)&(y<63)
        edge = .006*np.sin(.3*y)
        corrupt = edge+.005*np.cos(np.pi*(x-y)/2)
        corrupt[~keep]=np.nan
        copy=corrupt.copy()
        core = signal.interior(keep,8)
        self.assertLess(signal.energy(edge,core),.01)
        self.assertGreater(signal.energy(corrupt,core),.7)
        np.testing.assert_array_equal(copy,corrupt)
        self.assertEqual(signal.reversed_edges(x,core)["reversed"],0)
        self.assertGreater(signal.reversed_edges(x+corrupt*500,core)["reversed"],0)
        with self.assertRaises(ValueError):
            signal.energy(corrupt,np.ones_like(keep))

    def test_exact_plane_with_hole_and_independent_offset(self):
        z,n,m = plane()
        z[:,9:]+=4.0
        z[~m] = np.nan
        m[4:7,2:4] = False
        n[~m] = np.nan
        test=integrate(z,n,m,16,.3,passes=3)
        np.testing.assert_allclose(test[m],z[m],rtol=0.,atol=1.e-14)
        np.testing.assert_array_equal(test[~m],0.)

    def test_noise_and_gauge(self):
        z,n,m = plane()
        sig = np.random.default_rng(16).normal(0,.001,z.shape)
        sig[:,:8] -= sig[m&(np.indices(m.shape)[1]<8)].mean()
        test = integrate(z+sig,n,m,16,2.,passes=2)
        self.assertLess(float(np.std((test-z)[m])),.0003)
        dz = integrate(z+sig+12,n,m,16,2.,passes=2)
        np.testing.assert_allclose(dz[m]-test[m],12.,atol=.000001)

    def test_reject_invalid_samples(self):
        z,n,m = plane()
        for bad in (dict(confidence=np.zeros_like(z)),dict(step=0),dict(passes=0)):
            with self.assertRaises(ValueError):
                integrate(z,n,m,16,2.,**bad)
        n[m] *= -1
        with self.assertRaises(ValueError):
            integrate(z,n,m,16,2.)

    def test_reprojection_does_not_confuse_fidelity_with_accuracy(self):
        from dataclasses import replace
        z,n,m = plane()
        c = Camera(np.eye(3),16,[7,9,0])
        v = View("test",c,z.astype("f"),m,n,foreground=m)
        t = replace(v,z=v.z+.01)
        mesh = as_surface(c,stamp(t,rim=True)[0])
        self.assertEqual(projection(v,mesh,t)["front"],int(m.sum()))
        with self.assertRaises(ValueError):
            projection(v,mesh,v)
        with self.assertRaises(ValueError):
            projection(v,mesh,replace(t,valid=~m))
