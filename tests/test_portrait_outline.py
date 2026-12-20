"""An uneven backdrop and an outlier on only one side of the portrait."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pipeline'))
from skincam import silhouette
from portrait_contour import paired_offsets


class PortraitOutline(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((183,214))
        self.face = ((x-107)/72.)**2 + ((y-91)/83.)**2 < 1.
        self.labels = self.face.astype('B')*255
        self.x, self.y = x, y

    def test_colour_contrast_survives_an_exposure_gradient(self):
        for tone in [80,166]:
            for pigment in [[16,-5,-16],[-16,4,16]]:
                bg = (tone+(self.x-107)*.21).astype('B')
                rgb = np.repeat(bg[:,:,None],3,axis=-1)
                rgb[self.face] = np.array(pigment)+tone
                rgb[self.face & (self.x<107)] -= 44
                for labels in [None, self.labels]:
                    np.testing.assert_array_equal(silhouette(rgb,labels), self.face)

    def test_well_separated_foreground_and_false_label_strip(self):
        rgb = np.full((*self.x.shape,3),193,'B')
        rgb[self.face] = 67
        tags = self.labels.copy()
        tags[84:101,120:205] = 255
        mask = silhouette(rgb,tags)
        self.assertTrue(mask[self.face].all())
        self.assertFalse(mask[:,182:].any())
        np.testing.assert_array_equal(silhouette(rgb), self.face)
        with self.assertRaises(ValueError):
            silhouette(rgb,tags[:-1])

    def test_no_colour_estimate_from_blank_background(self):
        grey = np.full((*self.x.shape,3),138,'B')
        with self.assertRaises(ValueError):
            silhouette(grey)
        np.testing.assert_array_equal(silhouette(grey,self.labels), self.face)

    def test_no_spill_from_coloured_surround(self):
        bg = (148+(self.x-107)*.18).astype('B')
        rgb = np.repeat(bg[:,:,None],3,axis=-1)
        rgb[52:114] = [167,140,126]
        rgb[self.face] = 56
        np.testing.assert_array_equal(silhouette(rgb), self.face)

    def test_unreliable_side_cannot_displace_the_other(self):
        for opposite in [-24., 13., np.nan, np.inf, -np.inf, 2.]:
            for sign in [1,-1]:
                errors = np.array([[1.75,opposite]])[:,::sign]
                valid = np.array([[True,opposite != 2.]])[:,::sign]
                delta, trust = paired_offsets(errors,valid)
                np.testing.assert_array_equal(trust[:,::sign],[[1.,0.]])
                self.assertEqual(delta[0,::sign][0],1.75)
                self.assertTrue(np.all(np.isfinite(delta)))

    def test_supported_pair_keeps_its_original_asymmetry(self):
        x = np.array([[2.1,-.8],[.3,.14],[-2.2,-3.5]])
        actual, weights = paired_offsets(x,np.ones_like(x,bool))
        np.testing.assert_array_equal(weights,np.ones_like(x))
        np.testing.assert_array_equal(actual,.69*x+.31*x.mean(1,keepdims=True))


if __name__ == '__main__':
    unittest.main()
