"""The part, not the hairstyle name, supplies direction on the upper head."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pipeline'))
from hair_comb import comb_crown


class CrownFlow(unittest.TestCase):
    def setUp(self):
        x = np.linspace(-36,36,65)
        curl = np.c_[x,78+4.5*np.sin(x*.15),np.zeros_like(x)]
        self.p = np.stack([curl,curl-[0,0,66],curl-[0,62,0],curl+[0,8,0]])
        self.allowed = np.array([True,True,True,False])
        self.clear = np.full((256,256),28.,'f')
        self.field = np.full((256,256,2),[.8,0.],'f')

    def test_short_exposed_hair_keeps_anchors_and_locked_paths(self):
        before = self.p.copy()
        stats = comb_crown(self.p,self.allowed,self.field,self.clear,1.,65.)
        self.assertEqual(stats['moved'],1)
        self.assertLess(stats['after'],stats['before'])
        np.testing.assert_array_equal(self.p[:,0],before[:,0])
        np.testing.assert_array_equal(self.p[1:],before[1:])
        self.assertLessEqual(np.linalg.norm(self.p-before,axis=-1).max(),4.25+1e-6)

    def test_abstain_on_weak_contrast_crop_or_only_one_small_patch(self):
        before = self.p.copy()
        patch = self.field.copy()
        patch[:,:125] = 0.
        patch[:,131:] = 0.
        for field,width in ((self.field*.01,26.),(self.field,2.),(patch,27.)):
            self.clear.fill(width)
            self.assertIsNone(comb_crown(self.p,self.allowed,field,self.clear,1.,65.))
            np.testing.assert_array_equal(self.p,before)

    def test_reversing_traversal_does_not_reverse_the_target(self):
        for order in (-1,1):
            points = self.p[:,::order].copy()
            before = points.copy()
            metrics = comb_crown(points,self.allowed,self.field,self.clear,1.,65.)
            self.assertLess(metrics['after'],metrics['before'])
            self.assertTrue(np.all(np.diff(points[0,:,0])*order>0))
            np.testing.assert_array_equal(points[:,0],before[:,0])


if __name__ == '__main__':
    unittest.main()
