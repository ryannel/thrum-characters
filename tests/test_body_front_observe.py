"""Surface evidence must come from the fixed front, with test regions excluded."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, 'path', [str(ROOT/'proof/83-body'), str(ROOT/'pipeline'), *sys.path]):
    import h3_front_observe as observed
    from depth.rays import View
    from depth.camera import Camera
    from sculpt.surface import unit


class Evidence(unittest.TestCase):
    def test_exact_plane_and_conflicting_grid(self):
        y,x = np.indices((12,10))
        n = unit(np.full((*y.shape,3),[-.25,.25,1.]))
        valid = np.ones_like(y,bool)
        camera = Camera(np.eye(3),4,[0,0,0])
        def audit(z):
            return observed.contradiction(View("plane",camera,z,valid,n))
        self.assertEqual(audit((x+y)/16.)["worstDegrees"],0.)
        flat=audit(y*0.)
        self.assertEqual(flat["incompatible"],80)
        self.assertAlmostEqual(flat["worstDegrees"],np.degrees(np.arcsin(.25/np.sqrt(1.125))),3)
        noisy = View("flat",camera,x*0.,valid,n)
        self.assertEqual(observed.contradiction(noisy,margin=.1)["worstDegrees"],0.)
        self.assertEqual(observed.contradiction(noisy,margin=.01)["incompatible"],80)
        with self.assertRaises(ValueError):
            observed.contradiction(noisy,margin=-.1)

    def test_a_clear_axis_alone_cannot_rule_out_a_match(self):
        y,x = np.indices((10,13))
        n = unit(np.full((*y.shape,3),[.75,0.,1.]))
        result=observed.contradiction(View("conservative",Camera(np.eye(3),20,[0,0,0]),
                                            x*0.,np.ones_like(x,bool),n))
        self.assertEqual(result["incompatible"],0)

    def test_held_blocks_are_unused(self):
        y,x = np.indices((60,70))
        a = unit(np.dstack((x*.01,y*.01,np.ones_like(x))))
        rot = Rotation.from_euler("x",14.,degrees=True).as_matrix()
        b = a@rot
        use = np.ones_like(y,bool)
        fit,report = observed.calibrate(a,b,use,block=10)
        np.testing.assert_allclose(fit,rot,atol=1.e-9)
        self.assertEqual(report["heldAfter"]["over10"],0)
        b[(y//10+x//10)%2==1]=[0.,0.,1.]
        again,other = observed.calibrate(a,b,use,block=10)
        np.testing.assert_array_equal(again,fit)
        self.assertGreater(other["heldAfter"]["over10"],0)
        with self.assertRaises(ValueError):
            observed.calibrate(a,b,np.zeros_like(use),block=10)
