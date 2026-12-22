"""Visible colour and local contrast controls use the signed photo's scale."""
import unittest

import numpy as np
from PIL import Image

from tests.body_imports import study_imports

with study_imports():
    import h3_face_fidelity as comparison


class FaceColour(unittest.TestCase):
    def test_signed_pixels_are_preserved_and_uniform_expansion_changes_nothing(self):
        image=np.random.default_rng(42).integers(32,224,(220,200,3),dtype=np.uint8)
        native=Image.fromarray(image)
        a,bounds=comparison.grid(native,[100.37,90.08,49.88])
        self.assertEqual(bounds,[44,40,156,172])
        np.testing.assert_array_equal(a,image[40:172,44:156])
        enlarged=native.resize((1200,1320),Image.Resampling.NEAREST)
        first=comparison.measure(native,[100,90,50])
        second=comparison.measure(enlarged,[600,540,300])
        self.assertEqual(first["values"],second["values"])
        np.testing.assert_equal(np.array(first["boxes"])*6,second["boxes"])

    def test_uniform_surface_shows_no_contrast_or_relative_redness(self):
        colour=np.full((132,112,3),164,np.float32)
        self.assertEqual(set(comparison.probe(colour)["values"].values()),{0})
        colour[59:73,48:65,0]+=25
        v=comparison.probe(colour)["values"]
        self.assertGreater(v["nose"],0)
        self.assertEqual(v["left"],0)
        colour[65:77:3,22:36:3,1]-=35
        v=comparison.probe(colour)["values"]
        self.assertGreater(v["left"],10)
        self.assertEqual(v["right"],0)

    def test_incomplete_windows_and_small_faces_are_rejected(self):
        image=Image.new("RGB",(300,300))
        for probe in ([10,80,50],[150,180,25],[150,180,float("nan")]):
            with self.assertRaises(ValueError):
                comparison.grid(image,probe)
