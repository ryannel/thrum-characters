"""Only numeric fixtures. Do not query a model or read a private photograph."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
with patch.object(sys,"path",[str(ROOT/"proof/83-body"),str(ROOT/"pipeline"),*sys.path]):
    import h3_front_bias as tests


class Cues(unittest.TestCase):
    def test_pinhole_interpretation_on_held_pixels(self):
        y,x=np.mgrid[:70,:80]
        a,b=(x-38.)/120.,(y-30.)/121.
        # n=(-0.3,0.2,1) and points (a*z, -b*z, -z) lie on a plane.
        z=2/(1.+.3*a+.2*b)
        xyz=np.dstack([a*z,b*z,z])
        n=tests.unit(np.broadcast_to([-.3,.2,1.],xyz.shape))
        train=(x//6+y//6)%2==0
        intr=tests.fit_lens(xyz,train)
        self.assertTrue(np.allclose(intr,[[120.,38.],[121.,30.]]))
        self.assertEqual(tests.residual_pixels(xyz,intr,~train),[0.,0.])
        pred=tests.predicted_slopes(xyz,n,intr,80.,~train)
        dz_dx=-.15*z*z/120.
        dz_dy=-.10*z*z/121.
        goal=tests.unit(np.dstack([80*dz_dx,-80*dz_dy,np.ones_like(z)]))
        self.assertTrue(np.allclose(pred,goal[~train],atol=1.e-7))
        with self.assertRaises(ValueError):
            tests.fit_lens(-xyz,train)

    def test_derivative_and_break_in_slope(self):
        y,x=np.mgrid[:55,:55]
        p=np.dstack([x*.03,-y*.01,np.ones_like(x)])
        a=tests.bend(p)
        mask=(x==26)&(y==28)
        self.assertAlmostEqual(tests.compare_spots(a,mask)["centre"]["absolute"],0.)
        p[28,29,0]-=.03
        row=tests.compare_spots(tests.bend(p),mask)
        self.assertEqual(row["centre"]["negative"],1)
        self.assertAlmostEqual(row["nearby"]["absolute"],0.)
        with self.assertRaises(ValueError):
            tests.compare_spots(a,x==0)

    def test_local_height_probe_ignores_plane_and_parabola(self):
        y,x=np.mgrid[:64,:64]
        z=2.*x-.34*y+.83*(x*x+y*y)
        def detrended(field):
            return .25*tests.contrast(field,6)-tests.contrast(field,3)
        self.assertTrue(np.allclose(detrended(z)[8:-8,8:-8],0.,atol=1.e-8))
        z[32,32]+=.01
        self.assertAlmostEqual(detrended(z)[32,32],.0075)
