"""Preserve local relief and distinguish common depth bias from accurate planes."""
import unittest
from dataclasses import replace

import numpy as np

from tests.body_imports import study_imports

with study_imports():
    import h3_patch_controls as controls
    from depth.integration import range_shift as adjust


class Displacement(unittest.TestCase):
    def test_dead_zone_and_large_outlier(self):
        delta = np.array([-.65,.4,1.05,100.])
        out,weight = adjust.pressure(delta,delta,adjust.Options())
        np.testing.assert_array_equal(out[:2],0.)
        np.testing.assert_allclose(weight[:2],.1)
        self.assertGreater(out[2],.3)
        self.assertLess(out[3],.04)
        self.assertTrue((weight>0.).all())

    def test_both_perspective_and_parallel_relief(self):
        for k in (0.,.34,1.3):
            case,truth = controls.fixture(k)
            selected,z,note = adjust.fit(**case)
            self.assertTrue(np.all(np.diff(note["costs"])<0.))
            np.testing.assert_array_equal(selected,np.flatnonzero(case["envelope"]))
            fixed = case["z"].copy()
            fixed.ravel()[selected] = z
            self.assertLess(np.median(abs(fixed-truth)),np.median(abs(case["z"]-truth)))
            x = np.arange(30,115)
            y = np.rint(61.+3.*np.cos(x/27.)).astype(int)
            def relief(h):
                return np.median(h[y,x]-.5*(h[y+5,x]+h[y-5,x]))
            self.assertLess(abs(relief(fixed)-relief(truth)),15.e-6)
            self.assertLess(abs(relief(fixed)-relief(truth)),abs(relief(case["z"])-relief(truth)))

    def test_shared_false_peak_is_resisted(self):
        case,truth = controls.disagreement()
        def influence(protect):
            ids,z,_ = adjust.fit(**case,options=adjust.Options(protect=protect))
            return np.max(abs(z-truth.ravel()[ids]))
        self.assertLess(influence(True),.0001)
        self.assertGreater(influence(False),.0005)

    def test_invalid_support_and_weights(self):
        for attr,value in (("reach",0.),("share",1.01),("knee",np.nan),("penalty",-1.)):
            with self.assertRaises(ValueError):
                replace(adjust.Options(),**{attr:value})
        case,_ = controls.fixture()
        for attr,value in (("vertex",-np.ones_like(case["vertex"])),
                           ("envelope",np.ones_like(case["envelope"])),
                           ("normal",np.zeros_like(case["normal"])),
                           ("tight",case["tight"][:-1])):
            with self.assertRaises(ValueError):
                adjust.fit(**dict(case,**{attr:value}))
