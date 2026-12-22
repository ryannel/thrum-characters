"""Known outlines for the unsupported strip of an open front stamp."""
import unittest
from types import SimpleNamespace
from dataclasses import dataclass

import numpy as np

from tests.body_imports import study_imports

with study_imports():
    import h3_balance_contour as colour
    from h3_capture_review import geometry
    from depth.integration.fringe import extend


class Margin(unittest.TestCase):
    def setUp(self):
        y,x = np.indices((19,21))
        self.domain = (y>1)&(y<17)&(x>1)&(x<19)&(x!=9)
        self.valid = self.domain&(y>3)&(y<15)&(x!=8)&(x!=10)
        self.z = np.where(self.valid,np.where(x<9,.1,-.12),np.nan)
        self.n = np.where(self.valid[:,:,None],[0,0,1.],np.nan)

    def test_isolated_plane_on_each_side_of_a_gap(self):
        out = extend(self.z,self.n,self.domain,self.valid,1000)
        np.testing.assert_array_equal(out[self.valid],self.z[self.valid])
        np.testing.assert_allclose(out[:,:9][self.domain[:,:9]],.1,atol=1.e-12)
        np.testing.assert_allclose(out[:,10:][self.domain[:,10:]],-.12,atol=1.e-12)
        self.assertTrue(np.isnan(out[~self.domain]).all())

    def test_diagonal_tip_and_slope_signs(self):
        self.domain[1,1] = True
        y,x = np.indices(self.z.shape)
        plane = .02+(.4*x-.25*y)/1200
        self.z[self.valid] = plane[self.valid]
        self.n[self.valid] = [-.4,-.25,1.]
        out = extend(self.z,self.n,self.domain,self.valid,1200,reach=1.e6)
        np.testing.assert_allclose(out[self.domain],plane[self.domain],atol=1.e-12)
        other = self.z.copy()
        other[self.domain&~self.valid] = -.45
        np.testing.assert_array_equal(out,extend(other,self.n,self.domain,self.valid,1200,reach=1.e6))

    def test_no_anchor_or_missing_measured_ray(self):
        self.domain[-1,-1] = True
        with self.assertRaisesRegex(ValueError,"anchor"):
            extend(self.z,self.n,self.domain,self.valid,1000)
        self.domain[self.valid] = False
        with self.assertRaises(ValueError):
            extend(self.z,self.n,self.domain,self.valid,1000)


class Shadow(unittest.TestCase):
    def test_only_a_detached_floor_coloured_upward_patch_is_disputed(self):
        y,x = np.indices((100,100))
        inside = (x>8)&(x<61)&(y>8)&(y<95)
        shadow = (x==64)&(y==86)
        foot = (x==68)&(y==86)
        side = (x==71)&(y==86)
        fg = inside | ((x>59)&(x<76)&(y>80)&(y<92))
        m = inside|shadow|foot|side
        rgb = np.where((inside|foot)[:,:,None],[183,142,125],[195,190,186]).astype("uint8")
        n = np.zeros_like(rgb,float)
        n[:,:,2] = 1
        n[shadow|foot] = [0,.8,.6]
        view = SimpleNamespace(valid=m,foreground=fg,normal=n)
        suspect = colour.floor_islands(rgb,view,75)
        np.testing.assert_array_equal(suspect,shadow)
        np.testing.assert_array_equal(colour.floor_islands(rgb,view,88),False)

    def test_fit_cannot_hide_a_measured_miss_in_its_evaluation_view(self):
        @dataclass
        class Grid:
            valid: np.ndarray
            foreground: np.ndarray
            z: np.ndarray
        all_true = np.ones((8,9),bool)
        original = Grid(all_true,all_true,np.zeros_like(all_true,float))
        subset = all_true.copy()
        subset[6,1] = False
        with self.assertRaises(ValueError):
            geometry(original,subset)
        fitted = geometry(original,subset,1)
        np.testing.assert_array_equal(fitted.valid,subset)
        self.assertEqual(original.valid.sum(),72)
        self.assertIs(fitted.z,original.z)

    def test_rejects_warm_shadow_without_touching_missing_finger(self):
        y,x = np.indices((80,70))
        body = (x>15)&(x<44)&(y>=2)&(y<=72)
        shadow = (y>60)&(y<=70)&(x>=44)&(x<61)
        mask = body|shadow
        m = body & (x<42)
        image = np.full((*mask.shape,3),224,np.uint8)
        image[body] = [190,148,133]
        image[shadow] = [172,160,151]
        result = colour.feet(image,mask,m,55)
        np.testing.assert_array_equal(result,body)
        self.assertTrue(np.array_equal(result[:55],mask[:55]))
        pinned = shadow & (y==65) & (x<50)
        self.assertTrue(colour.feet(image,mask,m|pinned,55)[m|pinned].all())
        image[:] = [150,149,147]
        self.assertTrue(np.array_equal(colour.feet(image,mask,m,55),mask))
        with self.assertRaises(ValueError):
            colour.feet(image,mask,~mask,55)
