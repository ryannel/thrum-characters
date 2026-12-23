"""Only the unsupported outer row can change along camera rays."""
from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np

from tests.body_imports import study_imports
from tests.test_body_sensor import camera

with study_imports():
    import h3_edge_audit as audit
    import h3_perimeter_fit as fit
    from sculpt.surface import Surface


class Perimeter(unittest.TestCase):
    def setUp(self):
        self.cam = camera(.9)
        self.xyz = np.array([[10.25,10.25,.04],[10.25,30.25,.03],
                             [30.25,30.25,.02],[30.25,10.25,.01]])
        self.points = self.cam.unproject(self.xyz)
        self.faces = np.array([[0,1,2],[0,2,3]])
        self.edge = np.array([True,True,False,False])
        self.hit = lambda p:fit.outline(self.cam,(6,6,36,36),self.faces,p)

    def test_skip_open_banks_at_inner_cuts(self):
        mask = np.zeros((3,4),bool)
        mask[1,1:3] = True
        ring = np.arange(2,12)
        outer = fit.exterior(mask,ring,12)
        np.testing.assert_array_equal(np.flatnonzero(outer),np.arange(2,8))
        for bad in (ring[1:],ring[::-1],np.r_[ring,12],ring.astype(float)):
            with self.assertRaises(ValueError):
                fit.exterior(mask,bad,12)

    def test_keep_only_safe_edge_moves(self):
        proposed = self.xyz.copy()
        proposed[0,0] -= 2.
        proposed[1,2] -= .002
        new = self.cam.unproject(proposed)
        self.assertFalse(np.array_equal(self.hit(self.points)>=0,self.hit(new)>=0))
        single = np.array([True,False,False,False])
        old = self.points
        after = fit.protect(old,new,self.faces,self.edge,self.hit)
        np.testing.assert_array_equal(self.hit(old)>=0,self.hit(after)>=0)
        np.testing.assert_array_equal(after[0],old[0])
        safe = fit.protect(old,new,self.faces,single,self.hit)
        np.testing.assert_array_equal(safe[1:],new[1:])
        with self.assertRaisesRegex(ValueError,"retain"):
            fit.protect(old,new,self.faces,~self.edge,self.hit)

    def test_change_in_depth_requires_exact_declaration_and_ray(self):
        proposed = self.xyz.copy()
        proposed[0,2] -= .002
        original = Surface(self.points,self.faces,np.zeros(4))
        allow = np.array([True,False,False,False])
        def check(new,allowed,mark=False):
            mesh = replace(original,xyz=self.cam.unproject(new))
            mesh.xyz[1:] = original.xyz[1:]
            support = mark*allow
            return audit.shape(original,mesh,support,np.arange(4),support,
                               self.cam,self.hit(self.points)>=0,2,inferred=allowed)
        with patch.object(audit,"SIZE",(36,36)):
            # Use coordinates from the same camera as the complete silhouette.
            self.hit = lambda p:fit.outline(self.cam,(0,0,36,36),self.faces,p)
            for bad in (None,~allow,allow[:2],allow.astype(int)):
                with self.assertRaisesRegex(ValueError,"open bank"):
                    check(proposed,bad)
            with self.assertRaisesRegex(ValueError,"open bank"):
                check(proposed,allow,True)
            self.assertEqual(check(proposed,allow)["moved"],1)
            proposed[0,1] += .005
            with self.assertRaisesRegex(ValueError,"open bank"):
                check(proposed,allow)
