"""Silhouette-based calibration uses geometry only, in the caller's units."""
from dataclasses import replace
from pathlib import Path
import sys
import unittest
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'pipeline'))
from depth import epipolar
from depth.rays import View
from depth.camera import Camera


def solid(unit=1.):
    # Source points can hide surfaces in a strip. Their maximum along the
    # positive world Z axis is exactly the right wall in the side image.
    y,x = np.indices((56,42))
    extent = 5+(y//2)%14
    fg = (4<=y)&(y<52)&(x>6)&(x<34)
    z = ((extent+7.)-np.abs(x-21)*.4+3.25)/1.7
    a = Camera(np.eye(3),1/unit,[21.,29.,7.*unit])
    b = Camera(np.array([[0,0,1],[0,1,0],[-1,0,0]]),1/unit,[8.,29.,31.*unit])
    mask = (y>=4)&(y<52)&(x>=3)&(x<=extent+8)
    return View('A',a,z,fg,foreground=fg),b,mask


class StripCalibration(unittest.TestCase):
    def test_exact_scale_offset_perpendicular_and_units(self):
        for unit in (1.,.001,1000.):
            a,c,b = solid(unit)
            w = epipolar.strips(a,'B',c,b)
            self.assertEqual(w.sine,1.)
            self.assertTrue(w.usable.all())
            np.testing.assert_allclose(w.residual(1.7*unit,-3.25*unit),0.,atol=1.e-12*unit)
            fit = epipolar.fit([w])
            self.assertFalse(fit['endpoint'])
            self.assertAlmostEqual(fit['scale']/unit,1.7,places=6)
            self.assertAlmostEqual(fit['bias']/unit,-3.25,places=5)
            self.assertGreater(fit['zeroLoss'],fit['loss'])

    def test_world_transform_and_witness_depth_offset_do_not_matter(self):
        a,c,b = solid()
        R = Rotation.from_euler('XYZ',[12.,51.,87.],degrees=True).as_matrix()
        a = replace(a,camera=Camera(a.camera.R@R,a.camera.scale,a.camera.offset))
        c = Camera(c.R@R,c.scale,c.offset+[0.,0.,-723.])
        w = epipolar.strips(a,'B',c,b)
        np.testing.assert_allclose(w.residual(1.7,-3.25),0.,atol=1.e-10)

    def test_crop_and_missing_range_have_no_credit(self):
        a,c,b = solid()
        b[4:8,0] = True
        ok = a.valid.copy()
        ok[20:27,:] = False
        w = epipolar.strips(replace(a,valid=ok),'B',c,b)
        self.assertTrue(w.cropped.any() and (~w.available).any())
        self.assertEqual(int(w.usable.sum()),epipolar.fit([w])['strips']['B'])
        self.assertTrue(w.foreground.all())
        self.assertTrue(np.isnan(w.residual(1.7,-3.25)[~w.common]).all())

    def test_profiles_keep_pixels_that_can_become_the_maximum(self):
        a,c,b = solid()
        for angle in (-57.,42.,138.):
            R = Rotation.from_euler('Y',angle,degrees=True).as_matrix()
            rows = epipolar.strips(a,'B',Camera(R,1,c.offset),b)
            first,zero,z,target = epipolar._lines(rows)
            for scale in (0.,.1,1.,2.,9.,1.e4):
                reduced = np.maximum.reduceat(zero+scale*z,first)-target
                np.testing.assert_allclose(reduced,rows.residual(scale,0.)[rows.usable],atol=1.e-10)

    def test_different_affine_decoders_give_the_same_physical_prediction(self):
        a,c,b = solid()
        original = epipolar.fit([epipolar.strips(a,'B',c,b)])
        coded = replace(a,z=4.5*a.z-31.)
        rec = epipolar.fit([epipolar.strips(coded,'B',c,b)])
        first = original['scale']*a.z+original['bias']
        second = rec['scale']*coded.z+rec['bias']
        np.testing.assert_allclose(first,second,atol=1.e-6,rtol=0.)

    def test_parallel_singular_and_disjoint_do_not_imply_a_scale(self):
        a,c,b = solid()
        for R in (np.eye(3),np.diag([-1.,1.,-1.])):
            with self.assertRaisesRegex(ValueError,'Parallel'):
                epipolar.strips(a,'B',Camera(R,1,c.offset),b)
        with self.assertRaisesRegex(ValueError,'overlap'):
            epipolar.strips(a,'B',Camera(c.R,1,c.offset+[0.,100.,0.]),b)
        with self.assertRaisesRegex(ValueError,'Constant'):
            epipolar.fit([epipolar.strips(replace(a,z=np.ones_like(a.z)),'B',c,b)])

    def test_zero_slope_is_flagged_on_reversed_envelope(self):
        a,c,b = solid()
        flip = replace(a,z=-a.z)
        result = epipolar.fit([epipolar.strips(flip,'B',c,b)])
        self.assertEqual(result['scale'],0.)
        self.assertTrue(result['endpoint'])

    def test_isolated_far_code_does_not_limit_the_slope_on_matching_outlines(self):
        a,c,b = solid()
        z = a.z.copy()
        z[11,7] = -1.e6
        w = epipolar.strips(replace(a,z=z),'B',c,b)
        p = epipolar.fit([w])
        self.assertGreater(p['scale'],2.*p['extentLimit'])
        self.assertAlmostEqual(p['scale'],1.7,places=6)
        self.assertFalse(p['endpoint'])
        for scale in np.linspace(p['maxScale'],10.*p['maxScale'],12):
            errors = w.residual(scale,0.)[w.usable]
            self.assertGreaterEqual(abs(errors-np.median(errors)).mean(),p['zeroLoss']-1.e-10)

    def test_profile_loss_equalises_witnesses(self):
        a,c,b = solid()
        shortened = np.roll(b,3,axis=1)
        shortened[25:,:] = False
        groups = [epipolar.strips(a,'B',c,b),epipolar.strips(a,'C',c,shortened)]
        fit = epipolar.fit(groups)
        errors = [abs(w.residual(fit['scale'],fit['bias'])[w.usable]).mean() for w in groups]
        self.assertAlmostEqual(fit['loss'],np.mean(errors))
        with self.assertRaises(ValueError):
            epipolar.fit(groups*2)
