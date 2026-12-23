"""Conflicting observations must not move the rejected depth trial by accident."""
import unittest

import numpy as np

from tests.body_imports import study_imports

with study_imports():
    import h3_front_interval as test
    from h3_patch_controls import disagreement


class Intervals(unittest.TestCase):
    def test_symmetric_common_part_and_sign(self):
        old = np.zeros(5)
        first = np.array([3.,2.,-2.,-1.,0.])
        other = np.array([-1.,1.,-1.,-3.,2.])
        for a,b in ((first,other),(other,first)):
            shift = test.target(old,a,b,np.ones(5),"common",1.,0.)
            np.testing.assert_array_equal(shift,[0.,1.,-1.,-1.,0.])

    def test_overlapping_depths_and_silent_conflict(self):
        old = np.zeros(5)
        first = np.array([3.,1.4,-1.4,-.4,0.])
        other = np.array([-1.,.2,-.2,.4,0.])
        pos = test.target(old,first,other,np.ones(5),"interval",.8,0.)
        np.testing.assert_array_equal(pos[[0,3,4]],0.)
        self.assertAlmostEqual(pos[1],-pos[2])
        self.assertGreater(pos[1],0.)
        with self.assertRaises(ValueError):
            test.target(old,first,other,np.zeros(5),"interval",.8,0.)

    def test_shared_false_depth_peak_remains_a_risk(self):
        targets = test.controls(*disagreement())
        self.assertLess(targets["overlap"][-1],80.)
        self.assertGreater(targets["common"][-1],200.)
