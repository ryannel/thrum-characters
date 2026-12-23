"""A common display transfer must leave every measured depth addressable."""
import unittest

import numpy as np

from tests.body_imports import study_imports

with study_imports():
    import h3_map_compare as compare
    from h3_map_sources import pack
    from h3_map_inputs import preview, checksum


class MapComparison(unittest.TestCase):
    def setUp(self):
        self.z=np.arange(15,dtype=np.float32).reshape(3,5)/8
        self.group=np.zeros(self.z.shape,np.uint8)
        self.group[:,1:3]=1
        self.tiles={}
        for y in range(0,3,2):
            for x in range(0,5,2):
                z=self.z[y:y+2,x:x+2]
                group=self.group[y:y+2,x:x+2]
                values=pack(np.zeros((*z.shape,3),np.float32),z,group)
                self.tiles[f"{x//2}-{y//2}"]=dict(x=x,y=y,w=z.shape[1],h=z.shape[0],values=values)
        self.item=dict(size=(5,3),tiles={k:k for k in self.tiles},counts={"Included":9})
        self.trace=dict(zero=1.,scale=.5)
        self.curve=(.25,.25)

    def decode(self):
        return compare.depth_image(self.item,2,self.tiles.__getitem__,self.trace,self.curve)

    def test_calibration_without_discarding_rejected_pixels(self):
        _,display,notes=self.decode()
        expected=preview(.5*(1.-self.z),np.ones_like(self.group),self.curve)
        np.testing.assert_array_equal(display,expected)
        self.assertTrue((display[self.group==1]>0).all())
        self.assertEqual(notes["data"],checksum(self.z.astype(float)))
        self.item["counts"]["Included"]=8
        with self.assertRaisesRegex(ValueError,"Different model samples"):
            self.decode()

    def test_invalid_tile_placement_or_size(self):
        for name,value in (("x",2),("values","AA==")):
            with self.subTest(name=name):
                tile=self.tiles["2-1"]
                original=tile[name]
                tile[name]=value
                with self.assertRaisesRegex(ValueError,"Wrong raw tile"):
                    self.decode()
                tile[name]=original
