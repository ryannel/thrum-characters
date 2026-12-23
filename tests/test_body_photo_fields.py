"""Synthetic camera-ray tests. No local captures, cloud worker or viewer needed."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import cv2
import numpy as np
from tests.body_imports import study_imports

with study_imports():
    import h3_photo_maps as photo
    import h3_photo_checks as checks
    import h3_photo_depth as z
    from depth.photo_fields import aperture, mosaic, period, slopes, trend


class SamePixel(unittest.TestCase):
    def test_signed_translations_and_unsupported_padding(self):
        a = np.arange(60).reshape(6,10)
        readings = np.array([a,np.roll(a,(1,-2),axis=(0,1)),np.roll(a,(-2,3),axis=(0,1))])
        v,n = mosaic.unshift(readings,[(0,0),(-2,1),(3,-2)])
        np.testing.assert_array_equal(v,a)
        self.assertEqual(n[2,2],3)
        self.assertEqual(n[5,9],1)
        rgb = np.broadcast_to(readings[...,None],(*readings.shape,3))
        q,_ = mosaic.unshift(rgb,[(0,0),(-2,1),(3,-2)])
        np.testing.assert_array_equal(q,np.stack([a]*3,axis=-1))
        with self.assertRaises(ValueError):
            mosaic.unshift(readings,[(0,0)]*2)

    def test_pixel_centres_match_through_an_offset_crop(self):
        box = (13,10,53,70)
        x,y = np.array([13.5,51.5]),np.array([10.5,68.5])
        u,v = mosaic.corrected_coordinates(x,y,box,(30,20))
        np.testing.assert_array_equal(u,[0,19])
        np.testing.assert_array_equal(v,[0,29])
        mask = np.zeros((90,60),bool)
        mask[11,14] = True
        t = mosaic.centre_mask(mask,box,(30,20))
        self.assertTrue(t[0,0])
        self.assertEqual(t.sum(),1)

    def test_footprint_uses_only_valid_subject_rays(self):
        a = np.full((4,4),np.nan)
        a[1,2],a[2,2] = .25,.75
        f = mosaic.Field("x",(0,0,4,4),a,np.isfinite(a))
        v,w = f.read(np.array([1.5,1.9,0]),np.array([1.5,1.,2.]))
        np.testing.assert_allclose(v,[.5,.25,.75])
        np.testing.assert_allclose(w,[.5,.9,0.])

    def test_rotation_resists_outliers_and_cannot_reflect(self):
        rng = np.random.default_rng(42)
        v = mosaic.unit(rng.normal(size=(500,3)))
        r = np.array([[0,1,0],[-1,0,0],[0,0,1.]])
        a = v@r.T
        a[:45] = rng.normal(size=(45,3))
        got = mosaic.rotation(a,v)
        np.testing.assert_allclose(got,r,atol=2.e-4)
        self.assertAlmostEqual(np.linalg.det(mosaic.rotation(-v,v)),1.)
        with self.assertRaises(ValueError):
            mosaic.rotation(np.ones_like(a),v)

    def test_gap_requires_both_colour_and_a_path_to_background(self):
        mask = np.zeros((140,180),bool)
        mask[10:133,10:166] = True
        mask[68:72,68:72] = False
        mask[68:72,:60] = False
        rgb = np.full((*mask.shape,3),[195,155,140],np.uint8)
        rgb[62:68] = (148,99,81)
        rgb[~mask] = 220
        original = mask.copy()
        for reach,expected in [(64,0),(68,32)]:
            rgb[68:72,60:reach] = 220
            cut,info = aperture.trace(rgb,mask,[(0,0,180,140)])
            self.assertEqual((cut^mask).sum(),expected)
            self.assertEqual(len(info),int(expected>0))
            self.assertFalse((cut&~mask).any())
            np.testing.assert_array_equal(mask,original)
        self.assertEqual(aperture.trace(rgb,mask,[])[1],[])

    def test_rise_uses_one_side_at_boundary_and_flags_isolated_site(self):
        feature = SimpleNamespace(scale=2.,center=(5.,5.),inverse_distance=0.)
        j,i = np.indices((11,11))
        live = (i>=2)&(i<=6)&(j>=2)&(j<=6)
        live[8,8] = True
        zmap = np.where(live,i*.125+j*.25,1.e6)
        v,ok = slopes.directions(zmap,live,np.array([2,4,6,8]),np.array([2,3,6,8]),feature)
        np.testing.assert_array_equal(ok,[1,1,1,0])
        np.testing.assert_allclose(v[:3],mosaic.unit(np.array([[-.25,.5,1.]]*3)),atol=2.e-7)

    def test_native_direction_encoding_and_background(self):
        mask = np.array([[0,1],[1,1]],bool)
        v = np.zeros((*mask.shape,3),"f")
        v[mask] = [[1.,0.,0.],[-1.,0.,0.],[0.,0.,1.]]
        with tempfile.TemporaryDirectory() as out:
            info = photo.normal_files(Path(out),mask,v)
            data = cv2.imread(out+"/normal16.png",cv2.IMREAD_UNCHANGED)[...,::-1]
            self.assertEqual(data.dtype,np.uint16)
            np.testing.assert_array_equal(data[0,0],0)
            np.testing.assert_array_equal(data[mask][:,0],[65535,1,32768])
            self.assertLess(info["maxAngleDeg"],.002)

    def test_native_depth_encoding_fixed_zero(self):
        mask = np.array([[0,1],[1,1]],bool)
        with tempfile.TemporaryDirectory() as out:
            from unittest.mock import patch
            v = np.lib.format.open_memmap(Path(out)/"depth.npy",mode="w+",dtype="f",shape=mask.shape)
            v[mask] = [-.25,0.,.25]
            info = {}
            with patch.object(photo,"source",return_value=mask):
                z.export(Path(out),mask,v,np.zeros_like(mask),info)
                data = cv2.imread(out+"/depth16.png",cv2.IMREAD_UNCHANGED)
                np.testing.assert_array_equal(data,[[0,1],[32768,65535]])
                v[0,1] = .251
                with self.assertRaises(ValueError):
                    z.export(Path(out),mask,v,np.zeros_like(mask),{})


class Agreement(unittest.TestCase):
    def test_trend_can_match_a_tilt_around_outliers(self):
        y,x = np.indices((80,100),dtype=float)
        x,y = x.ravel(),y.ravel()
        residual = .01-.0001*x+.0001*y
        noisy = residual.copy()
        noisy[::21] += .15
        a = trend.fit(x,y,noisy,(0,0,100,80),20.,knee=.001)
        np.testing.assert_allclose(a.read(x,y),residual,atol=.0002)
        with self.assertRaises(ValueError):
            trend.fit(x,y,residual,(1,1,100,80),20.)

    def test_depth_calibration_does_not_invert_direction(self):
        x = np.arange(1.,81.)
        a,b = trend.line(x,3.-2*x)
        np.testing.assert_allclose([a,b],[-2.,3.])
        for yy in (x,x*0.):
            with self.assertRaises(ValueError):
                trend.line(x,yy)

    def test_decoder_frequency_isolated_from_a_real_bend(self):
        y,x = np.indices((72,64))
        ref = ((x-15.)**2+.005*y*x+2*y)*.0001
        a,b = period.carrier(ref.shape)
        bias = .00001*a-.00002*b
        mask = np.ones_like(x,bool)
        mask[4:16,6:14] = False
        zmap = ref+bias
        fixed = period.fit(zmap,ref+12*bias,mask,pitch=8)
        self.assertTrue((fixed[~mask]==0).all())
        np.testing.assert_allclose(fixed[30:-6,8:-6],bias[30:-6,8:-6],atol=1.e-9)
        for raw in (ref,zmap):
            with self.assertRaises(ValueError):
                period.fit(zmap,raw,mask,pitch=8)

    def test_changes_measure_gain_as_well_as_correlation(self):
        y,x = np.indices((32,32))
        core = (x>8)&(x<24)&(y>8)&(y<24)
        scores = checks.changes(2*x+3,x,core,2)
        self.assertEqual(scores,dict(cos=1.,ratio=2.,relativeError=1.))
        vectors = np.stack([x,y,x+y],axis=-1)
        self.assertEqual(checks.changes(vectors,vectors,core,6)["relativeError"],0.)
