"""Use the whole measured surface to distinguish otherwise circular views."""

import unittest
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root/"pipeline"), str(root/".cache/surface80/deps")]
from clay import registration as reg
from depth.shell.surface import exterior
from base import unit,normals
from raster import interp, raster
from clay.project import Camera
import cv2


def object_test():
    x,y,z = np.mgrid[-48:49, -77:60, -48:49]
    ball = np.sqrt((x/35.)**2 + (y/35.)**2 + (z/35.)**2)-1
    stem = np.sqrt((x/21.)**2 + ((y+41.)/29.)**2 + ((z+1.)/23.)**2)-1
    start=np.array([-48.,-77.,-128.])
    def model(grid):
        return exterior(grid,start,1.,blur=.8,pairs=0)
    return model(ball),model(np.minimum(ball,stem))


def panel(v,t,pose):
    cam=Camera(*pose)
    hit,bar,_=raster(cam.project(v),t,184,184)
    seen=hit>=0
    f=np.zeros((*seen.shape,3),'f')
    f[seen]=unit(interp(normals(v,t),t,hit[seen],bar[seen]))@cam.R.T
    return SimpleNamespace(name='below',normal=f,mask=seen,points=None,
      sdf=cv2.distanceTransform(seen.astype('uint8'),cv2.DIST_L2,5),
      bottom=np.nonzero(seen)[0].max(),w=seen.shape[1],h=seen.shape[0],signs=[1.,1.,1.],cam=cam)

class TestSupplementalView(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.partial, (cls.v, cls.t) = object_test()
        cls.options = [np.float64([92.,92.,1.,0.,p,0.]) for p in [-7.,-67.]]

    def test_selects_both_steep_and_shallow_with_incorrect_contour_winner(self):
        support = SimpleNamespace(smooth=lambda _: self.v, tri=self.t)
        for truth in (0, 1):
            with self.subTest(pitch=self.options[truth][4]):
                o = panel(self.v, self.t, self.options[truth])
                # Slight contour noise favours the wrong hypothesis. The
                # round part has no pose cue, the extension does.
                options = [(.25 if i == truth else 0., p)
                           for i, p in enumerate(self.options)]

                def seeds(tile, v, t, span, body, *, candidates_out):
                    self.assertIs(v, self.partial[0])
                    candidates_out.extend(options)
                    tile.cam = Camera(*self.options[1-truth])
                    return dict(rank=0., basins=[], flags=[], camera=tile.cam.as_array().tolist())

                with (patch.object(reg, 'cranium', return_value=self.partial),
                      patch.object(reg.poles, 'fit', side_effect=seeds)):
                    report = reg.attach(o, None, support, 60.)
                self.assertEqual(o.cam.pitch, self.options[truth][4])
                self.assertEqual(report["selectedCamera"][4], self.options[truth][4])
                self.assertEqual(report["normalCheck"]["selection"]["pose"][4], o.cam.pitch)
                self.assertEqual("shallow supplemental view" in report["flags"], truth == 0)


class CameraRangeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.object(sys, "path", [str(root/"proof/80-surface"), *sys.path]):
            import bearing
        cls.mapper = bearing

    def test_corrected_sensor_and_bundle_applied_exactly_once(self):
        z = np.linspace(-65., 40., 801)
        for a,b,g,c in ((4.,27.,.25,12.),(3.82,-253.5,.937,62.)):
            fix = dict(scale=a, bias=b)
            bundle = dict(gain=g, center=c)
            encoded = self.mapper.composed(bundle, fix)
            expected = (z * a + b - c) * g + c
            np.testing.assert_allclose(self.mapper.calibrated(z, encoded), expected,
                                       atol=1e-12, rtol=0.)
            np.testing.assert_allclose(self.mapper.calibrated(self.mapper.in_frame(z, fix), bundle),
                                       expected, atol=1e-12, rtol=0.)
            self.assertTrue(np.all(np.diff(expected) > 0.))

    def test_unchanged_views_keep_original_arithmetic(self):
        z = np.linspace(-100., 100., 8192, dtype="f")
        old = dict(gain=.923, center=19.2)
        self.assertIs(self.mapper.in_frame(z, None), z)
        self.assertIs(self.mapper.composed(old, None), old)
        np.testing.assert_array_equal(self.mapper.calibrated(z, old), (z-19.2)*.923+19.2)

