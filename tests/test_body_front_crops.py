"""Only fill a colour exclusion in the preview when stored directions exist."""
import unittest

import numpy as np

from tests.body_imports import study_imports

with study_imports():
    import h3_front_crops as preview
    import h3_front_sampling as sampling


class Preview(unittest.TestCase):
    def setUp(self):
        self.mask = np.ones((48,96),bool)
        self.mask[:2,:] = False
        self.mask[18:23,25:29] = False
        self.mask[18:23,65:69] = False
        self.mask[34:36,50:55] = False
        self.measured = np.ones_like(self.mask)
        self.eyes = np.array([[30.,20.,1.],[70.,20.,1.]])

    def show(self):
        return preview.show_eyes(self.mask,self.measured,self.eyes,1024)

    def test_require_complete_enclosed_support(self):
        self.measured[22,27] = False
        added = self.show()&~self.mask
        self.assertEqual(added.sum(),20)
        self.assertTrue(added[20,67])
        self.assertFalse(added[20,26])
        self.mask[:18,66] = False
        self.assertTrue(np.array_equal(self.show(),self.mask))

    def test_exclude_other_holes_and_uncertain_landmarks(self):
        self.assertEqual((self.show()&~self.mask).sum(),40)
        self.eyes[0,2] = .3
        self.assertTrue(np.array_equal(self.show(),self.mask))
        self.eyes[1,2] = np.nan
        with self.assertRaises(ValueError):
            self.show()

    def test_pairs_at_same_spacing_use_visible_faces_and_count_multiplicity(self):
        hit = np.array([[0,1,1],[0,2,-1],[0,-1,1]])
        flags = np.array([False,True,False])
        self.assertEqual(sampling.pairs(hit,flags,2).tolist(),[[0,1],[0,1]])
        self.assertEqual(sorted(sampling.pairs(hit,flags,1).tolist()),[[0,1],[1,2]])
        self.assertEqual(sampling.pairs(hit,~np.ones(3,bool),1).shape,(0,2))
        for bad in (hit.astype(float),hit-1,hit+1):
            with self.assertRaises(ValueError):
                sampling.pairs(bad,flags,1)
        with self.assertRaises(ValueError):
            sampling.pairs(hit,flags,0)
